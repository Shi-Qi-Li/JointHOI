"""Give every object's 1024 points one shared order, so an index means the same place.

The stored order is farthest-point sampling from an arbitrary vertex. Here each object's
points, normalised as the object encoder sees them, are matched one to one to 1024 fixed
positions in the unit ball (least total squared distance). Only the order changes: every
point is kept, and object frames, motions and archives are not touched.

Writes ``point_order.npz`` (``names``, ``order``) next to the object file. Set
``dataset.point_order_path`` to it to use the order.

    python scripts/order_points.py data/arctic_hoigen_adapted/obj.pkl
"""

import argparse
import pickle
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from jointhoi.data.dataset import normalize_point_cloud


def basis(count=1024, seed=0):
    rng = np.random.default_rng(seed)
    direction = rng.normal(size=(count, 3))
    direction /= np.linalg.norm(direction, axis=1, keepdims=True)
    return direction * rng.uniform(size=(count, 1)) ** (1 / 3)


def shared_order(points):
    normalized = normalize_point_cloud(points)[0]
    return linear_sum_assignment(cdist(basis(len(points)), normalized, "sqeuclidean"))[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("objects", type=Path)
    parser.add_argument("--workers", type=int, default=32)
    args = parser.parse_args()
    output = args.objects.parent / "point_order.npz"
    if output.exists():
        raise FileExistsError(output)
    with args.objects.open("rb") as handle:
        clouds = pickle.load(handle)["obj_pcs"]
    names = sorted(clouds)
    with Pool(args.workers) as pool:
        order = np.stack(pool.map(shared_order, [clouds[name] for name in names], chunksize=8))
    if not (np.sort(order, axis=1) == np.arange(order.shape[1])).all():
        raise ValueError("An order is not a permutation")
    np.savez(output, names=np.array(names), order=order.astype(np.int64))
    print(f"Saved {output}: {len(names)} objects")


if __name__ == "__main__":
    main()
