"""Held-out hoi_gen objects and the sampling weights of the hoi_gen experiments.

Picks 160 hoi_gen objects that no arm trains on: 60 for development (``val``) and 100
for the final comparison (``test``), and writes up to three of each one's recorded clips
as test archives. Then, for each fold, the weights of these arms (hoi_gen always gets
half of the draws, as in ``scripts/build_hoigen_folds.py``):

* ``full``: every other hoi_gen object;
* ``tenth``: a random tenth of those objects;
* ``unrelated``: ``full`` without objects of the held-out ARCTIC objects' kinds;
* ``noresize``: ``full`` without the objects that ``--adapt`` resized.

    python scripts/build_hoigen_arms.py
    python scripts/build_hoigen_arms.py --root data/arctic_hoigen_refined  # weights only, same objects
"""

import argparse

import json
import pickle
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from build_hoigen_folds import is_near, object_weights
from split_arctic_folds import FOLDS

ROOT = Path("data/arctic_hoigen_adapted")
KEYS = ("x_lhand", "x_rhand", "x_obj", "x_obj_angle", "is_lhand", "is_rhand", "object_name",
        "action_name", "nframes", "text_object", "lhand_min_dist_raw", "rhand_min_dist_raw")


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--root", default=ROOT, type=Path)
    root = parser.parse_args().root
    record = ROOT / "heldout_objects.json"
    new = root == ROOT
    if new and record.exists():
        raise FileExistsError(record)
    infos = json.loads((root / "alignment.json").read_text())
    rng = np.random.default_rng(2026)
    names = rng.permutation(sorted(infos)).tolist()
    split = {"val": sorted(names[:60]), "test": sorted(names[60:160])}
    rest = names[160:]
    split["tenth"] = sorted(rest[: round(len(rest) / 10)])
    if not new and split != json.loads(record.read_text()):
        raise ValueError(f"{root} does not have the objects of {ROOT}")

    for fold in sorted(FOLDS):
        if not (root / "folds" / fold / "data_train.npz").exists():
            continue
        with np.load(root / "folds" / fold / "data_train.npz", allow_pickle=True) as archive:
            data = {key: archive[key] for key in ("object_name", "action_name", "source")}
            hoigen = data["source"] != "arctic"
            if new and fold == "C":  # recorded clips do not depend on the fold, apart from a shift
                arrays = {key: archive[key] for key in KEYS}
                for part in ("val", "test"):
                    rows = []
                    for name in split[part]:
                        own = np.flatnonzero((data["object_name"] == name) & (data["source"] == "hoigen"))
                        rows += sorted(rng.choice(own, min(3, len(own)), replace=False).tolist())
                    np.savez(ROOT / f"heldout_{part}.npz", **{k: v[rows] for k, v in arrays.items()})
                    print(f"{part}: {len(split[part])} objects, {len(rows)} clips")
                del arrays
        with open(f"data/arctic/folds/{fold}/balance_weights_train.pkl", "rb") as handle:
            arctic = np.asarray(pickle.load(handle))
        own = {key: value[hoigen] for key, value in data.items()}
        kept = ~np.isin(own["object_name"], split["val"] + split["test"])
        near = np.array([
            any(is_near(infos[name], held_out) for held_out in FOLDS[fold])
            for name in own["object_name"].tolist()
        ])
        arms = {"full": kept, "tenth": np.isin(own["object_name"], split["tenth"]), "unrelated": kept & ~near}
        resized = {name for name, info in infos.items() if info.get("scale", 1) != 1}
        arms["noresize"] = kept & ~np.isin(own["object_name"], sorted(resized))
        for arm, keep in arms.items():
            weights = np.concatenate([0.5 * arctic / arctic.sum(), 0.5 * object_weights(own, keep)])
            with (root / "folds" / fold / f"balance_weights_{arm}.pkl").open("wb") as handle:
                pickle.dump(weights.tolist(), handle)
            print(f"fold {fold} {arm}: {len(set(own['object_name'][keep]))} hoi_gen objects, {keep.sum()} clips")
    if new:
        record.write_text(json.dumps(split, indent=1))


if __name__ == "__main__":
    main()
