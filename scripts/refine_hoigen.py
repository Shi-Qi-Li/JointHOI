"""Refine adapted hoi_gen clips: refit hands on resized objects, extend joint motions.

Used by ``scripts/build_hoigen_folds.py --adapt --refine``. ARCTIC's data is not changed.

* ``refit``: resizing an object keeps every hand's pose, which leaves fingers inside the
  object. Wrist and fingers get a small correction, smooth over the clip, that takes them
  out of it, while the points that were touched stay in contact.
* ``extend``: hoi_gen opens joints about 37 degrees, ARCTIC about 109. Open and close
  clips are stretched from the closed pose towards the object's own joint limit. A hand on
  the moving part turns with it, so its contacts are kept. The stretch is reduced where it
  would push a hand into the object.
"""

import json
from pathlib import Path

import numpy as np
import torch

from jointhoi.guidance.contact_inner import _hand_vertices
from jointhoi.utils.rotation import (
    axis_angle_to_rot6d, axis_angle_to_rotmat, rot6d_to_axis_angle, rot6d_to_rotmat, rotmat_to_rot6d
)

SIDES = {"lhand": "is_lhand", "rhand": "is_rhand"}
OPENING, CLOSING = ("open", "unfold", "extend"), ("close", "fold", "retract")
TOUCH = 0.005  # points this close to the original hand are its contact
ATTACHED = 0.015  # a hand this close to a part can hold it
WIDEST = np.radians(160)  # ARCTIC's widest openings
MIN_CHANGE = np.radians(8)  # joint change of a clip that counts as opening or closing
DEEPER = 0.004  # extra penetration an extension may cost
STRETCHES = (1.0, 0.8, 0.6, 0.4, 0.2, 0.0)


def joint_ranges(hoigen_dir, bimart_raw):
    """Per object (closed, lower, upper) angle, as stored by ``convert_hoigen.py``."""
    ranges = {}
    for line in (Path(hoigen_dir) / "clips.jsonl").open():
        clip = json.loads(line)
        if clip["joint_limits"] is None:
            continue
        info = json.loads(
            (Path(bimart_raw) / "meta/object_vtemplates" / clip["key"] / "info.json").read_text()
        )["clip"]
        sigma, turns = float(info["template_frame"]["sigma"]), 2 * np.pi * clip["angle_shift_2pi"]
        closed, a, b = (
            sigma * (q - info["q_ref"]) - turns for q in (clip["q_closed"], *clip["joint_limits"])
        )
        ranges[clip["key"]] = closed, min(a, b), max(a, b)
    return ranges


def unique_motions(data, rows):
    """Rows of one motion (the hand variants of an event) share arrays: {first row: rows}."""
    groups = {}
    for row in rows:
        key = b"".join(data[k][row].tobytes() for k in ("x_obj", "x_obj_angle", "x_lhand", "x_rhand"))
        groups.setdefault((data["object_name"][row], key), []).append(int(row))
    return {members[0]: members for members in groups.values()}


def pose_object(points, normals, top, x_obj, angle):
    """Posed points and normals; all inputs are per frame."""
    cos, sin = angle.cos(), angle.sin()

    def pose(value):
        x, y, z = value.unbind(-1)
        turned = torch.stack([cos * x + sin * y, cos * y - sin * x, z], dim=-1)
        return torch.where(top[..., None], turned, value) @ rotation.transpose(1, 2)

    rotation = rot6d_to_rotmat(x_obj[:, 3:9])
    return pose(points) + x_obj[:, None, :3], pose(normals)


@torch.no_grad()
def squared(a, b):
    """Squared distances for finding nearest points. Centred, so that float32 suffices."""
    center = b.mean(1, keepdim=True)
    a, b = a - center, b - center
    return a.square().sum(-1)[..., None] + b.square().sum(-1)[:, None] - 2 * a @ b.transpose(1, 2)


def pick(values, index):
    return values.gather(1, index[..., None].expand(-1, -1, 3))


def depths(vertices, points, normals, square=None):
    """How far each hand vertex lies behind the surface at its nearest object point."""
    index = (squared(vertices, points) if square is None else square).argmin(-1)
    offset = pick(points, index) - vertices
    behind = (offset * pick(normals, index)).sum(-1)
    near = offset.detach().square().sum(-1) < 0.03 ** 2
    return torch.where(near, behind.clamp_min(0), torch.zeros_like(behind))


def tensors(objects, names, device):
    return (
        torch.from_numpy(np.stack([objects["obj_pcs"][n] for n in names])).float().to(device),
        torch.from_numpy(np.stack([objects["obj_pc_normals"][n] for n in names])).float().to(device),
        torch.from_numpy(np.stack([objects["obj_pc_top"][n] for n in names]).astype(bool)).to(device),
    )


def smooth_basis(counts, device, spacing=8):
    """[frames, knots] weights of all clips: corrections are blends of a few knots per clip."""
    blocks = []
    for count in counts:
        knots = torch.linspace(0, count - 1, max(2, int(np.ceil(count / spacing)) + 1))
        width = 0.7 * (knots[1] - knots[0]).clamp_min(1)
        weights = (-0.5 * ((torch.arange(count)[:, None] - knots) / width).square()).exp()
        blocks.append(weights / weights.sum(1, keepdim=True))
    return torch.block_diag(*blocks).to(device)


def refit(data, objects, resized, touched, layers, device, steps=80, batch=32, inside=1.0, close=1.0, hold=0.0,
          log=print):
    """Refit the hands of ``resized`` objects in place. ``touched``: distances before resizing.

    ``inside``, ``close`` and ``hold`` weight leaving the object, staying near the given hand,
    and not letting go in frames where the given hand touches the object.
    """
    rows = np.flatnonzero(np.isin(data["object_name"], sorted(resized)))
    motions = unique_motions(data, rows)
    firsts = np.array(sorted(motions, key=lambda row: data["nframes"][row]))
    report = []
    for start in range(0, len(firsts), batch):
        part = firsts[start:start + batch]
        length = int(data["nframes"][part].max())
        frames = torch.arange(length, device=device)[None] < torch.from_numpy(data["nframes"][part]).to(device)[:, None]
        clip, frame = frames.nonzero(as_tuple=True)
        shapes = [value[clip] for value in tensors(objects, data["object_name"][part], device)]
        pose = torch.from_numpy(data["x_obj"][part, :length]).to(device)[clip, frame]
        angle = torch.from_numpy(data["x_obj_angle"][part, :length]).to(device)[clip, frame].reshape(-1, 1)
        points, normals = pose_object(*shapes, pose, angle)
        basis = smooth_basis(data["nframes"][part].tolist(), device)
        for side, flag in SIDES.items():
            used = np.array([data[flag][motions[row]].max() for row in part]) == 1
            if not used.any():
                continue
            original = torch.from_numpy(data[f"x_{side}"][part, :length]).to(device)[clip, frame]
            contact = torch.from_numpy(touched[side][part, :length]).to(device)[clip, frame] < TOUCH
            fingers = rot6d_to_axis_angle(original[:, 9:].reshape(-1, 6)).reshape(-1, 45)
            wrist = rot6d_to_rotmat(original[:, 3:9])
            move, turn, bend = (
                torch.zeros(basis.shape[1], size, device=device, requires_grad=True) for size in (3, 3, 45)
            )
            optimizer = torch.optim.Adam([
                {"params": [move], "lr": 1e-3}, {"params": [turn], "lr": 1e-2}, {"params": [bend], "lr": 2e-2},
            ])

            def current():
                rotation = axis_angle_to_rotmat(basis @ turn + 1e-9) @ wrist
                return torch.cat([
                    original[:, :3] + basis @ move, rotmat_to_rot6d(rotation).reshape(-1, 6),
                    axis_angle_to_rot6d((fingers + basis @ bend).reshape(-1, 3)).reshape(-1, 90),
                ], dim=1)

            before = None
            for step in range(steps):
                vertices = _hand_vertices(current(), layers[side])
                square = squared(vertices, points)
                depth = depths(vertices, points, normals, square)
                if before is None:
                    before = depth.detach().amax(1)
                    touching = square.amin((1, 2)) < 0.01 ** 2
                offset = points - pick(vertices, square.argmin(1))
                away = (offset.square().sum(-1) + 1e-10).sqrt()
                gap = (away - TOUCH).clamp_min(0) * contact
                loose = (away.amin(1) - TOUCH / 2).clamp_min(0) * touching
                loss = (
                    (depth * 100).square().sum() * inside
                    + ((gap * 100).square().sum(1) / contact.sum(1).clamp_min(1)).sum() * 20.0
                    + (loose * 100).square().sum() * hold
                    + ((basis @ move * 100).square().sum() * 0.05 + (basis @ turn).square().sum() * 2.0
                       + (basis @ bend).square().sum() * 0.3) * close
                )
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
            with torch.no_grad():
                result = current()
                after = depths(_hand_vertices(result, layers[side]), points, normals).amax(1)
            kept = torch.from_numpy(used).to(device)[clip]
            report.append(torch.stack([before[kept], after[kept]], 1).cpu())
            value = result.cpu().numpy()
            index = clip.cpu().numpy(), frame.cpu().numpy()
            for position in np.flatnonzero(used):
                own = index[0] == position
                for row in motions[part[position]]:
                    data[f"x_{side}"][row, index[1][own]] = value[own]
        if start // batch % 20 == 0:
            log(f"refit {start + len(part)}/{len(firsts)} motions", flush=True)
    report = torch.cat(report).numpy() * 1000
    log(f"refit: deepest hand point, median {np.median(report[:, 0]):.1f} -> {np.median(report[:, 1]):.1f} mm, "
        f"90th percentile {np.percentile(report[:, 0], 90):.1f} -> {np.percentile(report[:, 1], 90):.1f} mm")


def extend(data, objects, ranges, layers, rng, device, log=print):
    """Stretch open and close clips in place; ``ranges`` are in the clips' own (aligned) angles."""
    moving = np.isin(data["action_name"], OPENING + CLOSING)
    known = np.isin(data["object_name"], sorted(ranges))
    motions = unique_motions(data, np.flatnonzero(moving & known))
    roots = {side: layer.J_regressor[0] @ layer.v_template for side, layer in layers.items()}
    changes, chosen, skipped = [], [], 0
    for first, rows in motions.items():
        name, count = data["object_name"][first], int(data["nframes"][first])
        angle = data["x_obj_angle"][first, :count].reshape(-1).astype(np.float64)
        change = angle[-1] - angle[0]
        closed, low, high = ranges[name]
        opening = data["action_name"][first] in OPENING
        direction = np.sign(change) if opening else -np.sign(change)  # of opening
        shut = (direction * angle).min()  # the clip's most closed pose, or the closed pose beyond it
        if 0 < shut - direction * closed < WIDEST:
            shut = direction * closed
        room = min((direction * (high if direction > 0 else low)) - shut, WIDEST)
        wide = shut + max(room * rng.uniform(0.75, 1.0), (direction * angle).max() - shut)
        target = (direction * shut, direction * wide) if opening else (direction * wide, direction * shut)
        if abs(change) < MIN_CHANGE or abs(target[1] - target[0]) <= abs(change):
            skipped += 1
            continue
        progress = (angle - angle[0]) / change
        points, normals, top = tensors(objects, [name], device)
        pose = torch.from_numpy(data["x_obj"][first, :count]).to(device)
        shape = [value.expand(count, *value.shape[1:]) for value in (points, normals, top)]
        base = rot6d_to_rotmat(pose[:, 3:9])
        old = torch.from_numpy(angle).float().to(device)[:, None]
        world, world_normals = pose_object(*shape, pose, old)
        hands, attached, floor = {}, {}, {}
        for side, flag in SIDES.items():
            hands[side] = torch.from_numpy(data[f"x_{side}"][first, :count]).to(device)
            vertices = _hand_vertices(hands[side], layers[side])
            distance = squared(vertices, world).amin(1).clamp_min(0).sqrt()
            to_top = distance.masked_fill(~shape[2], 9).amin(1)
            to_base = distance.masked_fill(shape[2], 9).amin(1)
            near = torch.minimum(to_top, to_base) < ATTACHED
            attached[side] = bool(near.any() and (to_top < to_base)[near].float().mean() >= 0.5)
            floor[side] = depths(vertices, world, world_normals).amax(1).quantile(0.9)
        used = [side for side, flag in SIDES.items() if data[flag][rows].max() == 1]
        for stretch in STRETCHES:
            goal = [angle[0] + stretch * (target[0] - angle[0]), angle[-1] + stretch * (target[1] - angle[-1])]
            new = goal[0] + progress * (goal[1] - goal[0])
            value = torch.from_numpy(new).float().to(device)[:, None]
            if stretch == 0:
                result = hands
                break
            turn = torch.zeros(count, 3, device=device)
            turn[:, 2] = -(value - old)[:, 0]
            about = base @ axis_angle_to_rotmat(turn + 1e-9) @ base.transpose(1, 2)
            world, world_normals = pose_object(*shape, pose, value)
            result, fits = {}, True
            for side in SIDES:
                hand = hands[side]
                if attached[side]:  # MANO turns about its root joint, the part about the hinge
                    start = hand[:, :3] + roots[side] - pose[:, :3]
                    moved = (about @ start[..., None])[..., 0] + pose[:, :3] - roots[side]
                    rotation = about @ rot6d_to_rotmat(hand[:, 3:9])
                    hand = torch.cat([moved, rotmat_to_rot6d(rotation).reshape(-1, 6), hand[:, 9:]], dim=1)
                result[side] = hand
                if side in used:
                    depth = depths(_hand_vertices(hand, layers[side]), world, world_normals).amax(1)
                    fits &= bool(depth.quantile(0.9) <= floor[side] + DEEPER)
            if fits:
                break
        for row in rows:
            data["x_obj_angle"][row, :count] = new.astype(np.float32).reshape(data["x_obj_angle"][row, :count].shape)
            for side in SIDES:
                data[f"x_{side}"][row, :count] = result[side].cpu().numpy()
        changes.append((abs(change), abs(new[-1] - new[0])))
        chosen.append(stretch)
    changes = np.degrees(changes)
    log(f"extend: {len(changes)} motions ({skipped} left as they are), joint change median "
        f"{np.median(changes[:, 0]):.0f} -> {np.median(changes[:, 1]):.0f} deg; stretch used: "
        + ", ".join(f"{s}: {np.mean(np.array(chosen) == s):.0%}" for s in STRETCHES))
