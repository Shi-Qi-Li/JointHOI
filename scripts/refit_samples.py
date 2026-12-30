"""Move the hands of generated clips out of the object (optional last step after sampling).

Uses ``refit`` of ``scripts/refine_hoigen.py`` with the clip's own generated distance map
as the contact to keep: a small, smooth correction of wrist and fingers that leaves the
object, while points generated as touched stay in contact. The object motion, the prompts
and the distance maps are not changed. No recorded clip is used.

    python scripts/refit_samples.py --run outputs/x --samples test_5x   # writes outputs/x/test_5x_refit
"""

import argparse
import pickle
import sys
from pathlib import Path

import numpy as np
import torch
from omegaconf import OmegaConf

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from jointhoi.models import build_mano
from refine_hoigen import refit


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--run", required=True, type=Path)
    parser.add_argument("--samples", default="test_5x")
    parser.add_argument("--output", help="Default: <samples>_refit")
    parser.add_argument("--objects", default="data/arctic_hoigen_adapted/obj.pkl", type=Path)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--inside", type=float, default=1.0, help="Weight of the penetration term")
    parser.add_argument("--close", type=float, default=1.0, help="Weight that keeps the generated hand")
    parser.add_argument("--hold", type=float, default=50.0, help="Weight that keeps touching hands touching")
    args = parser.parse_args()
    device = torch.device("cuda")
    config = OmegaConf.load(args.run / "config.yaml")
    with args.objects.open("rb") as handle:
        objects = pickle.load(handle)
    path = config.dataset.get("point_order_path")
    orders = None
    if path:
        with np.load(path) as archive:
            orders = dict(zip(archive["names"].tolist(), archive["order"]))
    layers = {
        side: build_mano(config.mano_path, side == "rhand", config.dataset.flat_hand).to(device)
        for side in ("lhand", "rhand")
    }
    output = args.run / (args.output or f"{args.samples}_refit")
    output.mkdir(exist_ok=True)
    for file in sorted((args.run / args.samples).glob("repeat_*.npz"))[:args.repeats]:
        with np.load(file, allow_pickle=True) as archive:
            clips = {key: archive[key] for key in archive.files}
        names = clips["object_name"].astype(str)
        touched = {}
        for index, side in enumerate(("lhand", "rhand")):
            stored = clips["dmap_meters"][..., index * 1024:(index + 1) * 1024].astype(np.float32)
            if orders is not None:  # from the shared point order back to the object's own
                for row, name in enumerate(names.tolist()):
                    stored[row] = stored[row][:, np.argsort(orders[name])]
            touched[side] = stored
        data = {
            "x_lhand": clips["coarse_lhand"].astype(np.float32),
            "x_rhand": clips["coarse_rhand"].astype(np.float32),
            "x_obj": clips["obj"][..., :9].astype(np.float32),
            "x_obj_angle": clips["obj"][..., 9:].astype(np.float32),
            "is_lhand": clips["is_lhand"].astype(int), "is_rhand": clips["is_rhand"].astype(int),
            "object_name": names, "nframes": clips["nframes"].astype(int),
        }
        print(file.name, end=" ", flush=True)
        refit(data, objects, set(names.tolist()), touched, layers, device, inside=args.inside,
              close=args.close, hold=args.hold, log=lambda text, **_: print(text) if "deepest" in text else None)
        clips["coarse_lhand"], clips["coarse_rhand"] = data["x_lhand"], data["x_rhand"]
        np.savez(output / file.name, **clips)


if __name__ == "__main__":
    main()
