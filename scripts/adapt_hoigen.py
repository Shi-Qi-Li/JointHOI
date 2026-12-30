"""Adapt aligned hoi_gen clips to ARCTIC: object sizes, and lift / place clips.

Used by ``scripts/build_hoigen_folds.py --adapt``. ARCTIC's data is not changed.
"""

import numpy as np
import torch

from compute_arctic_dmaps import compute_distance_maps
from jointhoi.utils.rotation import rot6d_to_rotmat

SIDES = {"lhand": "is_lhand", "rhand": "is_rhand"}
SIZE_SPREAD = 0.25  # an object of an ARCTIC kind ends within +-25% of the ARCTIC object's size
CONTACT_BAND = 0.005  # anchors this much farther than the closest one belong to the contact
LOST_CONTACT = 0.015  # a resized clip whose hand no longer comes this close is dropped
HOLD = 0.005  # a grasp that is carried has every hand this close
MIN_CARRY = 0.05  # travel of the ARCTIC clips whose motion is reused


class ObjectClouds:
    """``ObjectRepository`` interface for point clouds held in memory."""

    def __init__(self, objects):
        self.objects = objects

    def get(self, name):
        return {
            "points": self.objects["obj_pcs"][name],
            "top_mask": self.objects["obj_pc_top"][name].astype(bool),
        }


def object_size(points):
    return float(np.linalg.norm(np.ptp(points, axis=0)))


def scale_factors(objects, arctic, same_kind, rng):
    """Per object: 1 if its size already fits ARCTIC, else the factor that makes it fit."""
    sizes = {name: object_size(points) for name, points in arctic["obj_pcs"].items()}
    largest = max(sizes.values())
    factors = {}
    for name in sorted(objects["obj_pcs"]):
        size = object_size(objects["obj_pcs"][name])
        low, high = 1 - SIZE_SPREAD, 1 + SIZE_SPREAD
        target = size
        if same_kind.get(name):
            reference = sizes[same_kind[name]]
            if not low * reference <= size <= high * reference:
                target = reference * rng.uniform(low, high)
        elif size > largest:
            target = largest * rng.uniform(low, 1.0)
        factors[name] = target / size
    return factors


def matrices(rot6d):
    shape = rot6d.shape[:-1]
    result = rot6d_to_rotmat(torch.from_numpy(np.asarray(rot6d, np.float32)).reshape(-1, 6))
    return result.numpy().reshape(*shape, 3, 3)


def pose_points(points, top, x_obj, angle):
    """Points in the world per frame, as ``transform_object`` poses them (on the CPU)."""
    posed = np.repeat(points[None].astype(np.float64), len(x_obj), axis=0)
    c, s = np.cos(angle), np.sin(angle)  # the hinge turns about -z
    x, y = points[top, 0], points[top, 1]
    posed[:, top, 0], posed[:, top, 1] = c * x + s * y, -s * x + c * y
    return posed @ matrices(x_obj[:, 3:9]).transpose(0, 2, 1) + x_obj[:, None, :3]


def match_size(data, objects, factors, layers, device):
    """Resize objects about their resting place and move each hand with its contact.

    Every hand keeps its pose and is shifted by the displacement of the object region it
    touches, so contacts stay where they are on the object. Returns the kept rows, their
    distance maps and those from before the resizing.
    """
    before = compute_distance_maps(data, ObjectClouds(objects), layers, device)
    original = {name: points.copy() for name, points in objects["obj_pcs"].items()}
    for name, factor in factors.items():
        objects["obj_pcs"][name] = (original[name] * factor).astype(np.float32)
    for row, name in enumerate(data["object_name"].tolist()):
        factor, count = factors[name], int(data["nframes"][row])
        if factor == 1:
            continue
        top = objects["obj_pc_top"][name].astype(bool)
        pose = data["x_obj"][row, :count], data["x_obj_angle"][row, :count]
        old = pose_points(original[name], top, *pose)
        new = pose_points(objects["obj_pcs"][name], top, *pose)
        rest = (old[0].min(axis=0) + old[0].max(axis=0)) / 2
        rest[2] = old[0][:, 2].min()  # resize about the point the object stands on
        move = (1 - factor) * (rest - data["x_obj"][row, 0, :3])
        for side in SIDES:
            distance = before[side][row, :count]
            frame, anchor = np.unravel_index(distance.argmin(), distance.shape)
            touched = (distance[frame] <= distance[frame, anchor] + CONTACT_BAND) & (top == top[anchor])
            shift = new[:, touched].mean(axis=1) + move - old[:, touched].mean(axis=1)
            data[f"x_{side}"][row, :count, :3] += shift.astype(np.float32)
        data["x_obj"][row, :count, :3] += move.astype(np.float32)

    after = compute_distance_maps(data, ObjectClouds(objects), layers, device)
    valid = np.arange(data["x_obj"].shape[1])[None] < data["nframes"][:, None]
    keep = np.ones(len(valid), dtype=bool)
    for side, flag in SIDES.items():
        closest = [np.where(valid, d[side].min(axis=-1), np.inf).min(axis=1) for d in (before, after)]
        keep &= ~((data[flag] == 1) & (closest[0] <= LOST_CONTACT) & (closest[1] > LOST_CONTACT))
    return keep, after, before


def carry_motions(arctic_clips):
    """Rigid object motion of ARCTIC's lift and place clips, relative to the resting pose."""
    motions = {}
    for row in np.flatnonzero(np.isin(arctic_clips["action_name"], ("lift", "place"))):
        count = int(arctic_clips["nframes"][row])
        pose = arctic_clips["x_obj"][row, :count]
        action = str(arctic_clips["action_name"][row])
        rest = 0 if action == "lift" else count - 1
        rotation = matrices(pose[:, 3:9])
        travel = pose[:, :3] - pose[rest, :3]
        if np.linalg.norm(travel, axis=1).max() < MIN_CARRY:
            continue
        hands = int(arctic_clips["is_lhand"][row]), int(arctic_clips["is_rhand"][row])
        motions.setdefault((action, hands), []).append((rotation @ rotation[rest].T, travel))
    return motions


def add_carries(data, arctic_clips, layers, rng):
    """Lift and place clips: a held hoi_gen grasp, moved as ARCTIC moves its objects.

    For every object and hand combination without such a clip, the frame with the firmest
    grasp is carried rigidly (object and hands together) along a random ARCTIC lift or
    place clip of the fold's training data. Contacts and distance maps stay as they are.
    """
    motions = carry_motions(arctic_clips)
    roots = {
        side: (layer.J_regressor[0] @ layer.v_template).cpu().numpy()
        for side, layer in layers.items()
    }
    length = data["x_obj"].shape[1]
    valid = np.arange(length)[None] < data["nframes"][:, None]
    grip = np.zeros(valid.shape)
    for side, flag in SIDES.items():
        active = data[flag][:, None] == 1
        grip = np.maximum(grip, np.where(active, data[f"{side}_min_dist_raw"].min(axis=-1), 0.0))
    grip = np.where(valid, grip, np.inf)
    groups, present = {}, set()
    for row, key in enumerate(zip(
        data["object_name"].tolist(), data["is_lhand"].tolist(), data["is_rhand"].tolist()
    )):
        groups.setdefault(key, []).append(row)
        present.add((*key, str(data["action_name"][row])))

    new = {key: [] for key in data}
    for (name, left, right), rows in sorted(groups.items()):
        row, frame = divmod(int(grip[rows].argmin()), length)
        row = rows[row]
        if grip[row, frame] > HOLD:
            continue
        for action in ("lift", "place"):
            pool = motions.get((action, (left, right)))
            if (name, left, right, action) in present or not pool:
                continue
            turn, travel = pool[rng.integers(len(pool))]
            count = len(travel)
            origin = data["x_obj"][row, frame, :3]
            clip = {key: data[key][row] for key in data}
            clip.update(action_name=action, nframes=count, source="hoigen_carry")
            for key in ("x_obj", "x_lhand", "x_rhand"):
                value = np.zeros_like(data[key][row])
                value[:count] = data[key][row, frame]
                rotation = turn @ matrices(data[key][row, frame, 3:9])
                value[:count, 3:9] = rotation[..., :2].reshape(count, 6)
                # MANO turns about its root joint, the object about its origin.
                root = roots[key[2:]] if key != "x_obj" else np.zeros(3)
                start = root + data[key][row, frame, :3] - origin
                value[:count, :3] = start @ turn.transpose(0, 2, 1) + origin + travel - root
                clip[key] = value
            for key in ("x_obj_angle", "lhand_min_dist_raw", "rhand_min_dist_raw"):
                value = np.zeros_like(data[key][row])
                value[:count] = data[key][row, frame]
                clip[key] = value
            for key in new:
                new[key].append(clip[key])
    return {key: np.concatenate([data[key], np.stack(new[key])]) for key in data}


def carry_texts(data):
    """Descriptions of the lift and place prompts, worded as Text2HOI words them."""
    forms = {"lift": ("lifting", "lifts", "lifted"), "place": ("placing", "places", "placed")}
    texts = {}
    for action, name, left, right in set(zip(
        data["action_name"].tolist(), data["text_object"].tolist(),
        data["is_lhand"].tolist(), data["is_rhand"].tolist(),
    )):
        if action not in forms:
            continue
        doing, does, done = forms[action]
        hands = "both hands" if left and right else "left hand" if left else "right hand"
        verb = action if left and right else does
        lines = (
            f"{action} {name} with {hands}.", f"{doing} {name} with {hands}.",
            f"{hands} {verb} {name}.", f"{name} is {done} with {hands}.",
        )
        texts[lines[0].capitalize()] = [line.capitalize() for line in lines]
    return texts
