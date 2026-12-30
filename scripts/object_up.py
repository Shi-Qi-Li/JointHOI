"""Resting "up" of every object in its own frame, the ``dataset.object_up_path`` input.

Tells the model how an object stands on the table, which ARCTIC's per-object frames do
not. It is the median over the first frames of an object's training clips. For ARCTIC's
held-out objects these are the official training sequences, which the fold itself leaves
out: no test clip is used.

    python scripts/object_up.py
"""

import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from jointhoi.utils.rotation import rot6d_to_rotmat


def main():
    ups = {}
    for fold in "ABC":  # every ARCTIC object is a training object of some fold
        path = f"data/arctic_hoigen_adapted/folds/{fold}/data_train.npz"
        with np.load(path, allow_pickle=True) as archive:
            names, source = archive["object_name"].astype(str), archive["source"]
            pose = torch.from_numpy(archive["x_obj"][:, 0, 3:9]).float()
        world_up = rot6d_to_rotmat(pose).numpy()[:, 2]
        order = np.argsort(names, kind="stable")
        for rows in np.split(order, np.flatnonzero(names[order][1:] != names[order][:-1]) + 1):
            rows = rows[source[rows] != "hoigen_carry"]
            if names[rows[0]] not in ups:
                up = np.median(world_up[rows], axis=0)
                ups[names[rows[0]]] = up / np.linalg.norm(up)
    output = Path("data/arctic_hoigen_adapted/object_up.npz")
    np.savez(output, names=np.array(list(ups)), up=np.stack(list(ups.values())).astype(np.float32))
    print(f"Saved {output}: {len(ups)} objects")


if __name__ == "__main__":
    main()
