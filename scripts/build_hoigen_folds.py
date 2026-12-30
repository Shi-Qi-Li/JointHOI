"""Mix hoi_gen into the held-out object folds, aligned to ARCTIC's object frames.

ARCTIC gives every object its own frame: z lies along the hinge and a positive angle
opens it, but the turn about the hinge differs per object. ARCTIC's data is used
unchanged. Every hoi_gen object (``scripts/convert_hoigen.py``) is re-framed to agree
with it, which moves neither the object nor the hands in the world:

1. Level hinges that open towards negative angles in the clip's own open / close
   segments are reversed, so that a positive angle opens, from the most closed pose.
   Scissors-like tools (upright hinge) swap their moving and fixed parts instead, which
   keeps z up. The two parts are interchangeable there.
2. The object is turned about its hinge to match one ARCTIC object: the one of its
   kind (``NEAR``), else the one with the most similar shape. Level hinges get that
   object's stored "up", upright hinges the turn that lines up the shapes.

This uses the stored shape and resting "up" of ARCTIC's objects, held-out ones
included, but none of the held-out objects' motions.

For each fold it writes one training archive (the fold's ARCTIC clips, then hoi_gen,
cropped to the frames training reads) and two sets of sampling weights:

* ``mixed``: ``--hoigen-share`` of the draws are hoi_gen, spread evenly over its
  objects, then over each object's actions;
* ``mixed_minus``: the same without hoi_gen objects of the held-out objects' kinds.

With ``--adapt`` (``scripts/adapt_hoigen.py``), hoi_gen objects that are too large for
ARCTIC are resized with their hands kept on the contact, and every object gets lift and
place clips that carry its grasp along the fold's ARCTIC training motions.

    python scripts/build_hoigen_folds.py
    python scripts/build_hoigen_folds.py --adapt hoigen_data=arctic_hoigen_adapted

``--refine`` (``scripts/refine_hoigen.py``, after ``--adapt``) refits the hands on resized
objects and stretches open and close clips towards the joint limits. Its archives store
distance maps as float16.

    python scripts/build_hoigen_folds.py --adapt --refine hoigen_data=arctic_hoigen_refined
"""

import argparse
import json
import pickle
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch
from omegaconf import OmegaConf

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from adapt_hoigen import ObjectClouds, add_carries, carry_texts, match_size, scale_factors
from compute_arctic_dmaps import compute_distance_maps
from jointhoi.data.dataset import _fallback_prompt
from jointhoi.data.objects import ObjectRepository
from jointhoi.models import build_mano
from jointhoi.utils.rotation import rot6d_to_rotmat
from refine_hoigen import extend, joint_ranges, refit
from split_arctic_folds import FOLDS

# "Up" of ARCTIC's resting objects in their own frames (x, y; z is the level hinge).
# From BimArt's preprocess/hoigen/arctic_frames.json.
LEVEL_UP = {
    "box": (0.6583, -0.7528), "capsulemachine": (-0.8300, -0.5576),
    "ketchup": (0.9949, 0.0978), "laptop": (0.1521, -0.9883),
    "mixer": (0.9854, -0.1701), "notebook": (-0.1685, 0.9856),
    "phone": (-0.0448, -0.9989), "waffleiron": (0.1428, -0.9897),
}
FACE_DOWN = {"phone"}  # rests on its front, so the shape decides between the two ways up
UPRIGHT = ("microwave", "scissors")
# hoi_gen types or families of each ARCTIC object's kind, as in BimArt's folds.
NEAR = {
    "laptop": ("laptop",), "notebook": ("binder",), "phone": ("flip_phone", "smartphone"),
    "waffleiron": ("contact_grill",), "box": ("family:boxes",), "capsulemachine": ("coffee_machine",),
    "mixer": ("stand_mixer",), "ketchup": ("bottle",), "microwave": ("microwave",),
    "espressomachine": ("coffee_machine",), "scissors": ("scissors", "snips"),
}
OPENING, CLOSING = ("open", "unfold", "extend"), ("close", "fold", "retract")
MOTION = ("x_lhand", "x_rhand", "x_obj", "x_obj_angle")
LABELS = ("is_lhand", "is_rhand", "object_name", "action_name", "nframes")


def load(path, extra, length):
    """Archive cropped to ``length`` frames, the part training reads."""
    with np.load(path, allow_pickle=True) as archive:
        data = {key: archive[key][:, :length] for key in MOTION}
        data.update({key: archive[key] for key in LABELS})
        data.update({name: archive[key] for name, key in extra.items()})
        for key in ("lhand_min_dist_raw", "rhand_min_dist_raw"):
            if key in archive.files:
                data[key] = archive[key][:, :length]
    data["nframes"] = np.minimum(data["nframes"], length)
    return data


def about_z(degrees):
    c, s = np.cos(np.radians(degrees)), np.sin(np.radians(degrees))
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def is_near(info, name):
    return info["type"] in NEAR[name] or f"family:{info['family']}" in NEAR[name]


def shape_errors(points, top, reference, reference_top, turns, device):
    """Mean nearest-point distance per turn, part to part, both scaled to RMS radius 1."""
    def scaled(cloud):
        cloud = torch.as_tensor(cloud, dtype=torch.float32, device=device)
        return cloud / cloud.square().sum(-1).mean().sqrt()

    source, target = scaled(points), scaled(reference)
    rotation = torch.as_tensor(
        np.stack([about_z(turn) for turn in turns]), dtype=torch.float32, device=device
    )
    errors = torch.zeros(len(turns), device=device)
    for part in (True, False):
        a = torch.einsum("tij,nj->tni", rotation, source[torch.as_tensor(top == part)])
        b = target[torch.as_tensor(reference_top == part)].expand(len(turns), -1, -1)
        distance = torch.cdist(a, b)
        errors += (distance.amin(2).mean(1) + distance.amin(1).mean(1)) / 4
    return errors.cpu().numpy()


def match_arctic(points, top, info, arctic, device):
    """(ARCTIC object, turn about z in degrees, shape error)."""
    level = info["hinge"] == "horizontal"
    names = list(LEVEL_UP) if level else list(UPRIGHT)
    same_kind = [name for name in names if is_near(info, name)]
    best = None
    for name in same_kind or names:
        shape = points, top, arctic["obj_pcs"][name], arctic["obj_pc_top"][name].astype(bool)
        if level:
            up, target = info["up"], LEVEL_UP[name]
            turn = np.degrees(np.arctan2(target[1], target[0]) - np.arctan2(up[1], up[0]))
            turns = np.array([turn, turn + 180] if name in FACE_DOWN else [turn])
        else:
            coarse = np.arange(0, 360, 5)
            turn = coarse[shape_errors(*shape, coarse, device).argmin()]
            turns = np.arange(turn - 4, turn + 5)
        errors = shape_errors(*shape, turns, device)
        if best is None or errors.min() < best[2]:
            best = name, float(turns[errors.argmin()]), float(errors.min())
    return best


def align(data, hoigen, infos, arctic, device):
    """Re-frame hoi_gen's objects and poses in place. Returns a record per object."""
    rows_of = defaultdict(list)
    for row, name in enumerate(data["object_name"].tolist()):
        rows_of[name].append(row)
    length = data["x_obj"].shape[1]
    valid = np.arange(length)[None] < data["nframes"][:, None]
    rotation = rot6d_to_rotmat(torch.from_numpy(data["x_obj"][..., 3:9]).reshape(-1, 6))
    rotation = rotation.reshape(-1, length, 3, 3).numpy()
    angle = data["x_obj_angle"][..., 0]
    last = np.maximum(data["nframes"] - 1, 0)
    change = angle[np.arange(len(angle)), last] - angle[:, 0]
    opening, closing = np.isin(data["action_name"], OPENING), np.isin(data["action_name"], CLOSING)
    squeezing = data["action_name"] == "squeeze"  # closes a pivot tool
    level_change = change * (opening * 1 - closing * 1)
    pivot_change = change * (opening * 1 - (closing | squeezing) * 1)
    record = {}
    for name, rows in rows_of.items():
        info = infos[name]
        points = hoigen["obj_pcs"][name].astype(np.float64)
        normals = hoigen["obj_pc_normals"][name].astype(np.float64)
        top = hoigen["obj_pc_top"][name].astype(bool)
        level = info["hinge"] == "horizontal"
        frame = np.eye(3)
        reverse = level and level_change[rows].sum() < 0
        swap = (
            not level and pivot_change[rows].sum() < 0
            and match_arctic(points, top, info, arctic, device)[0] == "scissors"
        )
        if reverse:
            up = np.array([info["up"][0], info["up"][1], 0.0])
            up /= np.linalg.norm(up)
            frame = 2 * np.outer(up, up) - np.eye(3)  # half a turn about "up": z -> -z
            points, normals = points @ frame.T, normals @ frame.T
        if swap:
            for row in rows:  # the moving part's pose becomes the base pose
                hinge = np.stack([about_z(-np.degrees(value)) for value in angle[row]])
                rotation[row] = rotation[row] @ hinge
            top = ~top
        if reverse or swap:
            closed = min(-angle[row][valid[row]].max() for row in rows)
            angle[rows] = np.where(valid[rows], -angle[rows] - closed, 0.0)
            pose = about_z(-np.degrees(closed))  # ARCTIC's hinge turns about -z
            points[top], normals[top] = points[top] @ pose.T, normals[top] @ pose.T
        match, turn, error = match_arctic(points, top, info, arctic, device)
        turn_matrix = about_z(turn)
        frame = turn_matrix @ frame
        hoigen["obj_pcs"][name] = (points @ turn_matrix.T).astype(np.float32)
        hoigen["obj_pc_normals"][name] = (normals @ turn_matrix.T).astype(np.float32)
        hoigen["obj_pc_top"][name] = top.astype(np.int64)
        rotation[rows] = rotation[rows] @ frame.T
        record[name] = {
            **info, "arctic_object": match, "turn": round(turn % 360, 1),
            "shape_error": round(error, 4), "reversed": bool(reverse), "swapped": bool(swap),
        }
    pose = rotation[..., :2].reshape(len(rotation), length, 6)
    data["x_obj"][..., 3:9] = np.where(valid[..., None], pose, 0.0)
    return record


def object_weights(data, keep):
    """Every kept object equally often, and every action of an object equally often."""
    pairs = list(zip(data["object_name"].tolist(), data["action_name"].tolist()))
    clips = Counter(pairs)
    actions = Counter(name for name, _ in clips)
    weights = np.array([1.0 / (actions[name] * clips[name, action]) for name, action in pairs])
    weights = weights * keep
    return weights / weights.sum()


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--folds", nargs="+", choices=sorted(FOLDS), default=sorted(FOLDS))
    parser.add_argument("--config", default="configs/arctic_hoigen_fold.yaml")
    parser.add_argument("--fold-config", default="configs/arctic_fold.yaml")
    parser.add_argument("--hoigen-dir", default="data/hoigen", type=Path)
    parser.add_argument("--hoigen-share", type=float, default=0.5)
    parser.add_argument("--adapt", action="store_true")
    parser.add_argument("--refine", nargs="*", choices=("refit", "extend"), help="Default: both")
    parser.add_argument(
        "--bimart-raw", default="/data/lishiqi/BimArt/data/hoigen_raw_arctic_original", type=Path,
        help="Export that data/hoigen was converted from, for the joint limits",
    )
    parser.add_argument("--seed", type=int, default=0, help="Random choices of --adapt")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("overrides", nargs="*", help="Config overrides, e.g. hoigen_data=...")
    args = parser.parse_args()
    overrides = OmegaConf.from_dotlist(args.overrides)
    if args.refine is not None and not args.adapt:
        parser.error("--refine needs --adapt")
    if args.refine == []:
        args.refine = ["refit", "extend"]

    def dataset(path, fold, arm="mixed"):
        selected = {"fold": fold, "arm": arm}
        return OmegaConf.merge(OmegaConf.load(path), overrides, selected).dataset

    existing = [
        path for path in (dataset(args.config, fold).data_path for fold in args.folds)
        if Path(path).exists()
    ]
    if existing and not args.overwrite:
        raise FileExistsError(f"{', '.join(existing)} exists; pass --overwrite to replace")
    config = OmegaConf.merge(OmegaConf.load(args.config), overrides)
    length = config.dataset.max_nframes
    device = torch.device(config.device if torch.cuda.is_available() else "cpu")
    source = dataset(args.fold_config, args.folds[0])

    with open(source.object_path, "rb") as handle:
        arctic = pickle.load(handle)
    with (args.hoigen_dir / "obj.pkl").open("rb") as handle:
        hoigen = pickle.load(handle)
    infos = json.loads((args.hoigen_dir / "objects.json").read_text())
    data = load(
        args.hoigen_dir / "data.npz",
        {"text_object": "text_object", "subject": "subject", "sequence": "seq_name"}, length,
    )
    stored = data["x_obj_angle"][:, 0].reshape(-1).copy()
    record = align(data, hoigen, infos, arctic, device)

    texts = {
        **json.loads((args.hoigen_dir / "text.json").read_text()),
        **json.loads(Path(source.text_path).read_text()),
    }
    prompts = {
        _fallback_prompt(*row).capitalize()
        for row in zip(*(data[k] for k in ("action_name", "text_object", "is_lhand", "is_rhand")))
    }
    if prompts - set(texts):
        raise ValueError(f"Prompts without descriptions: {sorted(prompts - set(texts))[:5]}")
    layers = {
        side: build_mano(config.mano_path, side == "rhand", config.dataset.flat_hand).to(device)
        for side in ("lhand", "rhand")
    }
    rng = np.random.default_rng(args.seed)
    if args.adapt:
        same_kind = {
            name: item["arctic_object"] for name, item in record.items()
            if is_near(item, item["arctic_object"])
        }
        factors = scale_factors(hoigen, arctic, same_kind, rng)
        if args.refine and "extend" in args.refine:  # joint limits in the aligned angles
            ranges = {}
            for name, limits in joint_ranges(args.hoigen_dir, args.bimart_raw).items():
                rows = np.flatnonzero(data["object_name"] == name)
                if len(rows):
                    sign = -1 if record[name]["reversed"] or record[name]["swapped"] else 1
                    shift = data["x_obj_angle"][rows[0], 0].item() - sign * stored[rows[0]]
                    closed, low, high = (sign * value + shift for value in limits)
                    ranges[name] = closed, min(low, high), max(low, high)
        keep, distances, touched = match_size(data, hoigen, factors, layers, device)
        data = {key: value[keep] for key, value in data.items()}
        distances = {side: value[keep] for side, value in distances.items()}
        if args.refine:
            if "refit" in args.refine:
                resized = {name for name, factor in factors.items() if factor != 1}
                refit(data, hoigen, resized, {s: v[keep] for s, v in touched.items()}, layers, device)
            if "extend" in args.refine:
                extend(data, hoigen, ranges, layers, np.random.default_rng(args.seed), device)
            distances = compute_distance_maps(data, ObjectClouds(hoigen), layers, device)
        for name, factor in factors.items():
            record[name]["scale"] = round(factor, 3)
        print(f"resized {sum(f != 1 for f in factors.values())} objects, "
              f"dropped {(~keep).sum()} clips that lost contact")
        carried = {**data, "action_name": np.full(len(data["nframes"]), "place")}
        texts = {**carry_texts({**data, "action_name": np.full(len(data["nframes"]), "lift")}),
                 **carry_texts(carried), **texts}
    # hoi_gen's meshes are not re-framed, so their paths are left out.
    merged = {"object_name": list(arctic["object_name"]) + list(hoigen["object_name"])}
    merged.update({
        key: {**hoigen[key], **arctic[key]}
        for key in ("obj_pcs", "obj_pc_normals", "obj_pc_top", "point_sets")
    })
    merged["obj_path"] = arctic["obj_path"]
    object_path = Path(config.dataset.object_path)
    object_path.parent.mkdir(parents=True, exist_ok=True)
    with object_path.open("wb") as handle:
        pickle.dump(merged, handle)
    Path(config.dataset.text_path).write_text(json.dumps(texts))
    (object_path.parent / "alignment.json").write_text(json.dumps(record, indent=1))

    if not args.adapt:
        distances = compute_distance_maps(data, ObjectRepository(object_path), layers, device)
    for side, values in distances.items():
        data[f"{side}_min_dist_raw"] = values
    data["source"] = np.full(len(data["nframes"]), "hoigen")
    print(f"hoi_gen: {len(data['nframes'])} clips, {len(record)} objects, "
          f"{sum(item['reversed'] for item in record.values())} reversed, "
          f"{sum(item['swapped'] for item in record.values())} with swapped parts")
    print("aligned to:", dict(Counter(item["arctic_object"] for item in record.values())))

    base = data
    for fold in args.folds:
        source, target = dataset(args.fold_config, fold), dataset(args.config, fold)
        clips = load(
            source.data_path,
            {"text_object": "object_name", "subject": "subject", "sequence": "sequence"}, length,
        )
        clips["source"] = np.full(len(clips["nframes"]), "arctic")
        with open(source.balance_weights_path, "rb") as handle:
            weights = np.asarray(pickle.load(handle))
        weights = weights / weights.sum()
        data = base
        if args.adapt:
            data = add_carries(base, clips, layers, rng)
            print(f"fold {fold}: {len(data['nframes']) - len(base['nframes'])} lift / place clips added")
        valid = np.arange(length)[None] < data["nframes"][:, None]
        # Same mean object start as the fold's ARCTIC clips.
        shift = clips["x_obj"][:, 0, :3].mean(axis=0) - data["x_obj"][:, 0, :3].mean(axis=0)
        moved = dict(data)
        for key in ("x_lhand", "x_rhand", "x_obj"):
            moved[key] = data[key].copy()
            moved[key][..., :3] += shift * valid[..., None]
        Path(target.data_path).parent.mkdir(parents=True, exist_ok=True)
        mixed = {key: np.concatenate([clips[key], moved[key]]) for key in clips}
        if args.refine:
            for key in ("lhand_min_dist_raw", "rhand_min_dist_raw"):
                mixed[key] = mixed[key].astype(np.float16)
        np.savez(target.data_path, **mixed)
        near = np.array([
            any(is_near(infos[name], held_out) for held_out in FOLDS[fold])
            for name in data["object_name"].tolist()
        ])
        for arm, keep in (("mixed", np.ones(len(near))), ("mixed_minus", ~near)):
            with open(dataset(args.config, fold, arm).balance_weights_path, "wb") as handle:
                pickle.dump(np.concatenate([
                    (1 - args.hoigen_share) * weights,
                    args.hoigen_share * object_weights(data, keep),
                ]).tolist(), handle)
        print(f"fold {fold}: {len(clips['nframes'])} ARCTIC + {len(near)} hoi_gen clips; "
              f"mixed_minus leaves out {near.sum()} clips of "
              f"{len(set(data['object_name'][near]))} objects; "
              f"hoi_gen shifted by {np.round(shift, 3).tolist()} m")


if __name__ == "__main__":
    main()
