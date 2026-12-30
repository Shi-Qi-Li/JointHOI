"""Split the ARCTIC archive into BimArt's three held-out object folds (unseen objects).

Each fold holds out one shape family. As in BimArt's folds:

* test: the held-out objects' official test sequences only. BimArt's official test
  is, per object, the first and the last three sequences sorted by subject and name.
* train: the official training sequences of the other objects. No clip of a held-out
  object, and no official test sequence of any object, is trained on.

The archive does not store which sequence a clip was cut from. This is recovered by
replaying Text2HOI's segment selection on the raw ARCTIC sequences and descriptions,
and every clip is checked against the raw object pose before anything is written.

For each fold this writes ``data_train.npz``, ``data_test.npz``, ``dmap_stats.npz``
and ``balance_weights_train.pkl`` to the paths in the config. The statistics and
weights use the training clips only.

    python scripts/split_arctic_folds.py --arctic-root /path/to/arctic
"""

import argparse
import pickle
import sys
from collections import Counter
from pathlib import Path

import numpy as np
from omegaconf import OmegaConf

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from compute_arctic_dmaps import compute_stats
from jointhoi.data.dataset import _fallback_prompt
from jointhoi.data.objects import ObjectRepository

# Held-out objects per fold, from BimArt's preprocess/hoigen/folds/{A,B,C}.json.
# Text2HOI's preprocessing leaves out espressomachine, so fold C tests the other two.
FOLDS = {
    "A": ("laptop", "notebook", "phone", "waffleiron"),  # two flat halves, level hinge
    "B": ("box", "capsulemachine", "ketchup", "mixer"),  # lid, cap or head on a bulky body
    "C": ("espressomachine", "microwave", "scissors"),  # vertical hinge
}
# Segments Text2HOI's preprocessing drops, besides those shorter than 20 frames.
SKIPPED = {("write", "notebook"), ("operate", "waffleiron"), ("push", "capsulemachine")}
MIN_FRAMES = 20


def list_sequences(raw_root, objects):
    """Object name -> its (subject, sequence) pairs, sorted by subject, then name."""
    sequences = {}
    for name in objects:
        paths = raw_root.glob(f"*/{name}_*.object.npy")
        sequences[name] = sorted(
            (path.parent.name, path.name[: -len(".object.npy")]) for path in paths
        )
        if len(sequences[name]) < 4:
            raise FileNotFoundError(f"Only {len(sequences[name])} {name} sequences in {raw_root}")
    return sequences


def replay_segments(description_root, sequences):
    """(subject, sequence, start, end, action, object) per clip, in archive order."""
    segments = []
    for subject in sorted({subject for pairs in sequences.values() for subject, _ in pairs}):
        for name, pairs in sequences.items():
            for sequence in [seq for owner, seq in pairs if owner == subject]:
                path = description_root / subject / sequence / "description.txt"
                for line in path.read_text().splitlines():
                    if not line.strip():
                        continue
                    frames, action = line.split(" ")[:2]
                    action = action.replace(",", "")
                    start, end = map(int, frames.split("-"))
                    start -= 1
                    if (action, name) in SKIPPED or end - start < MIN_FRAMES:
                        continue
                    segments.append((subject, sequence, start, end, action, name))
    return segments


def check_segments(segments, data, raw_root):
    if len(segments) != len(data["nframes"]):
        raise ValueError(f"Replayed {len(segments)} clips, archive has {len(data['nframes'])}")
    raw, wrong = {}, []
    for row, (subject, sequence, start, end, action, name) in enumerate(segments):
        key = subject, sequence
        if key not in raw:
            raw[key] = np.load(raw_root / subject / f"{sequence}.object.npy")
        pose = raw[key][start:end]  # angle, rotation (3), translation (3) in mm
        length = end - start
        if not (
            data["object_name"][row] == name
            and data["action_name"][row] == action
            and data["nframes"][row] == length == len(pose)
            and np.allclose(data["x_obj"][row, :length, :3], pose[:, 4:7] / 1000, atol=1e-4)
            and np.allclose(data["x_obj_angle"][row, :length, 0], pose[:, 0], atol=1e-4)
        ):
            wrong.append(row)
    if wrong:
        raise ValueError(f"{len(wrong)} clips do not match the raw data, e.g. rows {wrong[:10]}")


def prompt_keys(data):
    return [
        _fallback_prompt(action, name, left, right).capitalize()
        for action, name, left, right in zip(
            data["action_name"], data["object_name"], data["is_lhand"], data["is_rhand"]
        )
    ]


def balance_weights(data):
    """Text2HOI's weights: one over the number of clips that share the prompt."""
    keys = prompt_keys(data)
    counts = Counter(keys)
    return [1 / counts[key] for key in keys]


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--arctic-root", required=True, type=Path,
        help="ARCTIC folder with raw_seqs/ and description/",
    )
    parser.add_argument(
        "--source", default="data/arctic/data.npz", help="Output of compute_arctic_dmaps.py"
    )
    parser.add_argument("--config", default="configs/arctic_fold.yaml")
    parser.add_argument("--folds", nargs="+", choices=sorted(FOLDS), default=sorted(FOLDS))
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    outputs = {}
    for fold in args.folds:
        config = OmegaConf.merge(OmegaConf.load(args.config), {"fold": fold}).dataset
        train_path = Path(config.data_path)
        outputs[fold] = {
            "train": train_path,
            "test": train_path.with_name("data_test.npz"),
            "stats": Path(config.stats_path),
            "weights": Path(config.balance_weights_path),
        }
    existing = [str(p) for paths in outputs.values() for p in paths.values() if p.exists()]
    if existing and not args.overwrite:
        raise FileExistsError(f"{', '.join(existing)} exists; pass --overwrite to replace")

    with np.load(args.source) as archive:
        data = {key: archive[key] for key in archive.files}
    raw_root = args.arctic_root / "raw_seqs"
    # obj.pkl lists the objects in the order the archive was built in.
    objects = [str(name) for name in ObjectRepository(config.object_path).object_names]
    sequences = list_sequences(raw_root, objects)
    segments = replay_segments(args.arctic_root / "description", sequences)
    check_segments(segments, data, raw_root)
    print(f"All {len(segments)} clips match the raw sequences")

    data["subject"] = np.array([segment[0] for segment in segments])
    data["sequence"] = np.array([segment[1] for segment in segments])
    data["source_index"] = np.arange(len(segments))
    official_test = {pairs[i] for pairs in sequences.values() for i in (0, -3, -2, -1)}
    is_test = np.array([segment[:2] in official_test for segment in segments])

    for fold, paths in outputs.items():
        missing = sorted(set(FOLDS[fold]) - set(objects))
        if missing:
            print(f"fold {fold}: {', '.join(missing)} not in the archive, skipped")
        held_out = np.isin(data["object_name"], FOLDS[fold])
        train, test = (
            {key: value[rows] for key, value in data.items()}
            for rows in (np.flatnonzero(~held_out & ~is_test), np.flatnonzero(held_out & is_test))
        )
        distances = {side: train[f"{side}_min_dist_raw"] for side in ("lhand", "rhand")}
        stats = compute_stats(train, distances, config.max_nframes)

        for path in paths.values():
            path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(paths["train"], **train)
        np.savez(paths["test"], **test)
        np.savez(paths["stats"], **stats)
        with paths["weights"].open("wb") as handle:
            pickle.dump(balance_weights(train), handle)

        unseen = sorted(set(test["action_name"].tolist()) - set(train["action_name"].tolist()))
        print(f"fold {fold}: train {len(train['nframes'])} clips, test {len(test['nframes'])} clips")
        print(f"  test clips: {dict(Counter(test['object_name'].tolist()))}")
        print(f"  test actions never trained on: {', '.join(unseen) or 'none'}")
        print(f"  stats: { {key: round(float(value), 6) for key, value in stats.items()} }")


if __name__ == "__main__":
    main()
