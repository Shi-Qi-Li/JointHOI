"""Score generated clips of unseen objects against the recorded clips they were prompted from.

The usual metrics (contact ratio, action accuracy, FID) see neither a wrongly turned object
nor a hand on the wrong part. Per clip this measures:

* ``contact``: share of frames in which a used hand is within 1 cm of the object;
* ``place``: correlation between the hand-object distance pattern on the object and the
  recorded pattern of that object and hand, i.e. whether the right part is held;
* ``upright``: the object starts within 20 degrees of the recorded tilt (``tilt``, degrees);
* ``joint``: where the recorded joint moves by 15 degrees or more, the generated one moves
  the same way by at least half as much;
* ``success``: contact in at least 80% of the frames, upright, and ``joint`` where it applies;
* ``map_match``: correlation of the generated distance map with the generated hand.

    python scripts/score_unseen.py --run outputs/x --samples test_5x --data data/arctic/folds/C/data_test.npz
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from omegaconf import OmegaConf

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from compute_arctic_dmaps import nearest_vertex_distance
from jointhoi.data.objects import ObjectRepository
from jointhoi.guidance.contact_inner import _hand_vertices, transform_object
from jointhoi.models import build_mano
from jointhoi.utils.rotation import rot6d_to_rotmat

NEAR, UPRIGHT, MOVES = 0.01, 20.0, np.radians(15)
SIDES = ("lhand", "rhand")
METRICS = ("contact", "place", "tilt", "upright", "joint", "success", "map_match")


def correlation(a, b):
    a, b = a - a.mean(-1, keepdims=True), b - b.mean(-1, keepdims=True)
    return (a * b).sum(-1) / np.maximum(np.linalg.norm(a, axis=-1) * np.linalg.norm(b, axis=-1), 1e-9)


@torch.no_grad()
def distances(motion, objects, names, frames, layers, device):
    """[clips, frames, 1024] hand distances per side, in the stored point order."""
    result = {side: np.zeros((len(names), frames.shape[1], 1024), np.float32) for side in SIDES}
    rows = np.arange(len(names))[:, None]
    pose = motion["obj"][rows, frames]
    for name in np.unique(names):
        item, members = objects.get(str(name)), np.flatnonzero(names == name)
        points = torch.from_numpy(item["points"]).float().to(device)
        top = torch.from_numpy(item["top_mask"]).to(device)
        for part in np.array_split(members, len(members) // 128 + 1):
            anchors = transform_object(
                points, torch.from_numpy(pose[part].reshape(-1, 10)).float().to(device), "arctic", top
            )
            for side, layer in zip(SIDES, layers):
                hand = motion[side][part[:, None], frames[part]].reshape(-1, 99)
                vertices = _hand_vertices(torch.from_numpy(hand).float().to(device), layer)
                result[side][part] = nearest_vertex_distance(anchors, vertices).cpu().numpy().reshape(
                    len(part), -1, 1024
                )
    return result


def up_vectors(pose):
    """World "up" at the first frame, in the object's own frame."""
    return rot6d_to_rotmat(torch.from_numpy(pose[:, 0, 3:9]).float()).numpy()[:, 2]


def score(motion, maps, used, references, real, names, count):
    contact = np.stack([(maps[side].min(-1) < NEAR).mean(1) for side in SIDES], 1)
    place = np.full(contact.shape, np.nan)
    for row, name in enumerate(names.tolist()):
        for index, side in enumerate(SIDES):
            pattern = references(name, side, row)
            if used[row, index] and pattern is not None:
                place[row, index] = correlation(maps[side][row].mean(0), pattern)
    last = count - 1
    rows = np.arange(len(names))
    moved, wanted = (
        pose[rows, last, 9] - pose[rows, 0, 9] for pose in (motion["obj"], real["obj"])
    )
    cosine = (up_vectors(motion["obj"]) * up_vectors(real["obj"])).sum(-1)
    result = {
        "contact": np.where(used, contact, np.nan), "place": place,
        "tilt": np.degrees(np.arccos(np.clip(cosine, -1, 1))),
    }
    for key in ("contact", "place"):
        known = np.isfinite(result[key])
        total = np.where(known, result[key], 0).sum(1)
        result[key] = np.where(known.any(1), total / np.maximum(known.sum(1), 1), np.nan)
    result["upright"] = (result["tilt"] <= UPRIGHT).astype(float)
    applies = np.abs(wanted) >= MOVES
    done = (np.sign(moved) == np.sign(wanted)) & (np.abs(moved) >= np.abs(wanted) / 2)
    result["joint"] = np.where(applies, done, np.nan).astype(float)
    result["success"] = (
        (result["contact"] >= 0.8) & (result["upright"] == 1) & (done | ~applies)
    ).astype(float)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--run", required=True, type=Path)
    parser.add_argument("--samples", nargs="+", required=True, help="Sample folders inside the run")
    parser.add_argument("--data", nargs="+", required=True, help="Archive of each sample folder")
    parser.add_argument("--objects", default="data/arctic_hoigen_adapted/obj.pkl")
    parser.add_argument("--frames", type=int, default=16)
    args = parser.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    config = OmegaConf.load(args.run / "config.yaml")
    objects = ObjectRepository(args.objects)
    path = config.dataset.get("point_order_path")
    orders = ObjectRepository(args.objects, path).orders if path else None
    layers = [build_mano(config.mano_path, right, False).to(device) for right in (False, True)]

    for folder, archive in zip(args.samples, args.data):
        with np.load(archive, allow_pickle=True) as data:
            names, count = data["object_name"].astype(str), np.minimum(data["nframes"], 64)
            used = np.stack([data[f"is_{side}"] == 1 for side in SIDES], 1)
            real = {side: data[f"x_{side}"][:, :64] for side in SIDES}
            angle = data["x_obj_angle"][:, :64].reshape(len(names), -1, 1)
            real["obj"] = np.concatenate([data["x_obj"][:, :64], angle], -1)
            actions = data["action_name"].astype(str)
        frames = np.round(np.linspace(0, 1, args.frames)[None] * (count[:, None] - 1)).astype(int)
        real_maps = distances(real, objects, names, frames, layers, device)
        patterns = {side: real_maps[side].mean(1) for side in SIDES}

        def reference(leave_out):
            def pattern(name, side, row):
                rows = (names == name) & used[:, SIDES.index(side)]
                if leave_out:
                    rows[row] = False
                return patterns[side][rows].mean(0) if rows.any() else None
            return pattern

        table = {"real": score(real, real_maps, used, reference(True), real, names, count)}
        table["real"]["map_match"] = np.ones(len(names))
        repeats = []
        for file in sorted((args.run / folder).glob("repeat_*.npz")):
            with np.load(file, allow_pickle=True) as data:
                motion = {"lhand": data["coarse_lhand"], "rhand": data["coarse_rhand"], "obj": data["obj"]}
                predicted = data["dmap_meters"][np.arange(len(names))[:, None], frames].astype(np.float32)
            maps = distances(motion, objects, names, frames, layers, device)
            item = score(motion, maps, used, reference(False), real, names, count)
            match = np.full(used.shape, np.nan)
            for index, side in enumerate(SIDES):
                own = maps[side]
                if orders is not None:
                    order = np.stack([orders[name] for name in names.tolist()])
                    own = np.take_along_axis(own, order[:, None], axis=2)
                part = predicted[..., index * 1024:(index + 1) * 1024]
                match[:, index] = np.where(used[:, index], correlation(part, own).mean(1), np.nan)
            item["map_match"] = np.nanmean(match, 1)
            repeats.append(item)
        table["generated"] = {key: np.stack([item[key] for item in repeats]) for key in METRICS}
        summary = {}
        for kind, values in table.items():
            summary[kind] = {"all": {}}
            for name in np.unique(names).tolist():
                summary[kind][name] = {
                    key: float(np.nanmean(values[key][..., names == name]))
                    if np.isfinite(values[key][..., names == name]).any() else None for key in METRICS
                }
            for key in METRICS:  # every object counts equally
                known = [item[key] for name, item in summary[kind].items() if name != "all" and item[key] is not None]
                summary[kind]["all"][key] = float(np.mean(known))
        np.savez(
            args.run / folder / "scores.npz", object_name=names, action_name=actions,
            **{f"{kind}_{key}": table[kind][key] for kind in table for key in METRICS},
        )
        (args.run / folder / "scores.json").write_text(json.dumps(summary, indent=1))
        shown = [("real", "all"), ("generated", "all")]
        if len(summary["real"]) < 8:
            shown += [("generated", name) for name in summary["real"] if name != "all"]
        for kind, name in shown:
            row = summary[kind][name]
            print(f"{args.run.name:28s} {folder:12s} {kind:9s} {name:14s} " + " ".join(
                f"{key}={'-' if row[key] is None else format(row[key], '.0f' if key == 'tilt' else '.2f')}"
                for key in METRICS), flush=True)


if __name__ == "__main__":
    main()
