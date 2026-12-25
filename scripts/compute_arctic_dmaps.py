"""Add JointHOI's distance maps to a Text2HOI-preprocessed ARCTIC archive.

Text2HOI's ``data.npz`` has the hand/object motion but not the per-hand distance
maps JointHOI trains on. For every valid frame this computes the distance from
each of the 1024 object anchors to the nearest MANO vertex (paper Eq. 10), then
writes the archive described in ``docs/DATA.md`` together with ``dmap_stats.npz``.

Hands use the mean MANO shape, as in Contact Inner Guidance: the motion
representation has no shape parameters. Output paths, the MANO path, the object
file and the crop length are read from the config.

    python scripts/compute_arctic_dmaps.py --source /path/to/Text2HOI/data/arctic/data.npz
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import torch
from omegaconf import OmegaConf

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from jointhoi.data.objects import ObjectRepository
from jointhoi.guidance.contact_inner import _hand_vertices, transform_object
from jointhoi.models import build_mano

COPIED_KEYS = (
    "x_lhand", "x_rhand", "x_obj", "x_obj_angle", "is_lhand", "is_rhand",
    "object_name", "action_name", "nframes",
)
OPTIONAL_KEYS = ("subject", "source_index")


def nearest_vertex_distance(anchors, vertices, chunk=256):
    # Not torch.cdist: its default mode loses up to ~0.6 mm at contact range in
    # float32, and its exact mode is ~40x slower than this on GPU.
    pairs = zip(anchors.split(chunk), vertices.split(chunk))
    return torch.cat(
        [(a[:, :, None] - v[:, None]).square().sum(-1).amin(-1).sqrt() for a, v in pairs]
    )


@torch.no_grad()
def compute_distance_maps(data, objects, layers, device, batch_frames=2048):
    """Return ``{"lhand", "rhand"}`` arrays of shape [N, T, 1024], zero-padded."""
    count, length = data["x_obj"].shape[:2]
    valid = np.arange(length)[None] < data["nframes"][:, None]
    result = {side: np.zeros((count, length, 1024), dtype=np.float32) for side in layers}

    for name in np.unique(data["object_name"]):
        item = objects.get(str(name))
        points = torch.from_numpy(item["points"]).float().to(device)
        top_mask = torch.from_numpy(item["top_mask"]).to(device)
        rows, frames = np.nonzero(valid & (data["object_name"] == name)[:, None])
        for start in range(0, len(rows), batch_frames):
            index = rows[start:start + batch_frames], frames[start:start + batch_frames]
            pose = np.concatenate([data["x_obj"][index], data["x_obj_angle"][index]], axis=-1)
            anchors = transform_object(
                points, torch.from_numpy(pose).to(device), "arctic", top_mask
            )
            for side, layer in layers.items():
                motion = torch.from_numpy(data[f"x_{side}"][index]).to(device)
                distance = nearest_vertex_distance(anchors, _hand_vertices(motion, layer))
                result[side][index] = distance.cpu().numpy()
    return result


def compute_stats(data, distances, max_nframes):
    """Per-hand min/max over the frames training sees: front crop, hand present."""
    length = data["x_obj"].shape[1]
    used = np.arange(length)[None] < np.minimum(data["nframes"], max_nframes)[:, None]
    stats = {}
    for side, prefix in (("lhand", "ldmap"), ("rhand", "rdmap")):
        values = distances[side][used & data[f"is_{side}"].astype(bool)[:, None]]
        stats[f"{prefix}_min"] = values.min()
        stats[f"{prefix}_max"] = values.max()
    return stats


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--source", required=True, help="Text2HOI ARCTIC data.npz")
    parser.add_argument("--config", default="configs/arctic.yaml")
    parser.add_argument(
        "--reuse-stats", action="store_true",
        help="Keep the existing dmap_stats.npz (use for a test split)",
    )
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("overrides", nargs="*", help="e.g. dataset.data_path=out.npz")
    args = parser.parse_args()

    config = OmegaConf.merge(OmegaConf.load(args.config), OmegaConf.from_dotlist(args.overrides))
    if config.dataset.name != "arctic":
        raise ValueError("Only ARCTIC is supported")
    output, stats_path = Path(config.dataset.data_path), Path(config.dataset.stats_path)
    if output.exists() and output.samefile(args.source):
        raise ValueError("Refusing to write over the source archive")
    if args.reuse_stats and not stats_path.exists():
        raise FileNotFoundError(stats_path)
    written = [output] if args.reuse_stats else [output, stats_path]
    existing = [str(path) for path in written if path.exists()]
    if existing and not args.overwrite:
        raise FileExistsError(f"{', '.join(existing)} exists; pass --overwrite to replace")

    device = torch.device(config.device if torch.cuda.is_available() else "cpu")
    with np.load(args.source) as archive:
        data = {key: archive[key] for key in COPIED_KEYS}
        data.update({key: archive[key] for key in OPTIONAL_KEYS if key in archive.files})
    layers = {
        side: build_mano(config.mano_path, side == "rhand", config.dataset.flat_hand).to(device)
        for side in ("lhand", "rhand")
    }
    distances = compute_distance_maps(
        data, ObjectRepository(config.dataset.object_path), layers, device
    )
    for side, values in distances.items():
        if not np.isfinite(values).all():
            raise ValueError(f"Non-finite {side} distances")

    if not args.reuse_stats:
        stats = compute_stats(data, distances, config.dataset.max_nframes)
        stats_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(stats_path, **stats)
        print("stats:", {key: round(float(value), 6) for key, value in stats.items()})
    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        output, **data,
        lhand_min_dist_raw=distances["lhand"], rhand_min_dist_raw=distances["rhand"],
    )
    print(f"Saved {output}: {len(data['nframes'])} sequences, {int(data['nframes'].sum())} frames")


if __name__ == "__main__":
    main()
