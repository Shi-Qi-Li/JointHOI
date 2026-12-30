"""Generate one motion per clip of an ARCTIC test archive.

Batched version of ``sample.py``: same model, DDIM steps and Contact Inner
Guidance, with the object, hands and length taken from each test clip and the
prompt drawn from ``text.json``. Clip ``i`` of repeat ``r`` matches ``sample.py``
run with ``--seed noise_seed[i]``.

Each repeat is saved as ``repeat_<r>.npz`` with the keys Text2HOI's
``eval/evaluate.py`` reads for ``evaluation.metrics.stage=coarse`` (JointHOI has no
refiner), plus the generated distance maps in meters.
"""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from omegaconf import OmegaConf

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from jointhoi.data.dataset import _fallback_prompt, normalize_point_cloud
from jointhoi.data.objects import ObjectRepository
from jointhoi.diffusion import GaussianDiffusion
from jointhoi.diffusion.sampling import _ddim_step
from jointhoi.guidance.contact_inner import _hand_vertices, distance_map
from jointhoi.models import JointHOI, build_mano
from jointhoi.models.condition import build_condition, condition_dim
from jointhoi.models.text import encode_text, load_clip
from jointhoi.utils.rotation import rot6d_to_rotmat
from sample import load_pointnet, load_state

FEATURES = (99, 99, 10, 2048)


def initial_noise(seeds, lengths, device):
    """Same draws as ``sample_ddim`` for each clip, zero-padded to the longest clip."""
    state = [torch.zeros(len(seeds), max(lengths), size, device=device) for size in FEATURES]
    for row, (seed, length) in enumerate(zip(seeds, lengths)):
        generator = torch.Generator(device=device).manual_seed(int(seed))
        for part in state:
            part[row, :length] = torch.randn(
                (1, length, part.shape[-1]), generator=generator, device=device
            )[0]
    return state


def to_meters(dmap, stats):
    left, right = ((dmap + 1.0) * 0.5).chunk(2, dim=-1)
    left = left * (stats["ldmap_max"] - stats["ldmap_min"]) + stats["ldmap_min"]
    right = right * (stats["rdmap_max"] - stats["rdmap_min"]) + stats["rdmap_min"]
    return left.clamp_min(0.0), right.clamp_min(0.0)


def pose_points(points, top_mask, pose):
    """``transform_object`` for ARCTIC, with each row's own points and moving-part flags."""
    cos, sin = pose[:, 9:].cos(), pose[:, 9:].sin()  # the hinge turns about -z
    x, y, z = points.unbind(-1)
    turned = torch.stack([cos * x + sin * y, cos * y - sin * x, z], dim=-1)
    posed = torch.where(top_mask[..., None], turned, points)
    return posed @ rot6d_to_rotmat(pose[:, 3:9]).transpose(1, 2) + pose[:, None, :3]


def guide(prediction, valid, hands, points, top_mask, layers, stats, settings):
    """Contact Inner Guidance, with energy and gradient norm computed per clip."""
    rows, frames = valid.nonzero(as_tuple=True)
    anchors = pose_points(points[rows], top_mask[rows], prediction[2][rows, frames])
    targets = to_meters(prediction[3][rows, frames], stats)
    counts = valid.sum(dim=1)
    result = list(prediction)
    for side in range(2):
        used = hands[side][rows]
        if not used.any():
            continue
        clip, frame = rows[used], frames[used]
        with torch.enable_grad():
            motion = prediction[side][clip, frame].detach().clone().requires_grad_(True)
            implied = distance_map(_hand_vertices(motion, layers[side]), anchors[used])
            log_ratio = torch.log(implied + settings.epsilon) - torch.log(
                targets[side][used] + settings.epsilon
            )
            energy = (log_ratio.abs().mean(dim=-1) / counts[clip]).sum()
            gradient = torch.autograd.grad(energy, motion)[0]
        if settings.normalize_gradient:
            square = torch.zeros(len(valid), device=motion.device).index_add_(
                0, clip, gradient.square().sum(dim=-1)
            )
            gradient = gradient / square.sqrt().clamp_min(1e-8)[clip, None]
        result[side] = prediction[side].clone()
        result[side][clip, frame] -= settings.weight * gradient
    return result


@torch.no_grad()
def sample_batch(model, diffusion, condition, text, seeds, lengths, hands,
                 points, top_mask, layers, stats, sampling, guidance=True):
    """Sample clips. ``hands`` is a (left, right) pair of bool tensors.

    ``points`` and ``top_mask`` hold one object per clip.
    """
    if sampling.eta != 0 or sampling.cfg_scale != 1 or sampling.guidance.threshold is not None:
        raise NotImplementedError("Only eta=0, cfg_scale=1 and threshold=null are supported")
    device = condition.device
    state = initial_noise(seeds, lengths, device)
    valid = torch.arange(max(lengths), device=device)[None] < torch.tensor(lengths, device=device)[:, None]
    masks = [valid & hands[0][:, None], valid & hands[1][:, None], valid]
    timesteps = torch.linspace(diffusion.steps - 1, 0, sampling.steps, dtype=torch.long).tolist()
    for index, timestep in enumerate(timesteps):
        previous = timesteps[index + 1] if index + 1 < len(timesteps) else -1
        t = torch.full((len(lengths),), timestep, device=device, dtype=torch.long)
        prediction = model(
            *state, condition, t, text,
            valid_mask_lhand=masks[0], valid_mask_rhand=masks[1], valid_mask_obj=masks[2],
        )
        if guidance and timestep < diffusion.steps * sampling.guidance.start_ratio:
            prediction = guide(
                prediction, valid, hands, points, top_mask, layers, stats, sampling.guidance
            )
        state = [
            _ddim_step(current, estimate, timestep, previous, diffusion.alpha_bars, 0.0)
            for current, estimate in zip(state, prediction)
        ]
    return [part * mask[..., None] for part, mask in zip(state, (*masks, valid))]


def load_pipeline(config, checkpoint, device):
    model = JointHOI(
        hand_nfeats=99, obj_nfeats=config.model.obj_nfeats, dmap_nfeats=2048,
        cond_dim=condition_dim(config.model.get("object_points", False)),
        pointwise_maps=bool(config.model.get("pointwise_maps", False)),
        latent_dim=config.model.latent_dim, ff_size=config.model.ff_size,
        num_layers=config.model.num_layers, num_heads=config.model.num_heads,
        dropout=config.model.dropout, max_nframes=config.dataset.max_nframes,
        num_train_timesteps=config.diffusion.steps,
    )
    load_state(model, checkpoint, "cpu")
    diffusion = GaussianDiffusion(**OmegaConf.to_container(config.diffusion))
    layers = [
        build_mano(config.mano_path, right, config.dataset.flat_hand).to(device)
        for right in (False, True)
    ]
    with np.load(config.dataset.stats_path) as archive:
        stats = {key: float(archive[key]) for key in archive.files}
    return model.to(device).eval(), diffusion.to(device), layers, stats


def object_condition(pointnet, item, device, object_points=False):
    normalized, centroid, scale = normalize_point_cloud(item["points"])
    batch = [np.asarray(value, np.float32)[None] for value in (
        normalized, scale, centroid, item["top_mask"], item["up"]
    )]
    return build_condition(
        pointnet, *(torch.from_numpy(value).to(device) for value in batch), object_points
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--config", default="configs/arctic_split.yaml")
    parser.add_argument("--data", default="data/arctic/split/data_test.npz")
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument("--start-repeat", type=int, default=0)
    parser.add_argument("--seed", type=int, default=0, help="Repeat r uses seed + r")
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--no-guidance", action="store_true")
    parser.add_argument("overrides", nargs="*")
    args = parser.parse_args()
    config = OmegaConf.merge(OmegaConf.load(args.config), OmegaConf.from_dotlist(args.overrides))
    device = torch.device(config.device)

    with np.load(args.data) as archive:
        clips = {
            key: archive[key]
            for key in ("object_name", "action_name", "is_lhand", "is_rhand", "nframes")
        }
        text_objects = archive["text_object"] if "text_object" in archive.files else clips["object_name"]
    count = len(clips["nframes"])
    lengths = np.minimum(clips["nframes"], config.dataset.max_nframes)
    keys = np.array([
        _fallback_prompt(action, name, left, right).capitalize()
        for action, name, left, right in zip(
            clips["action_name"], text_objects, clips["is_lhand"], clips["is_rhand"]
        )
    ])
    with open(config.dataset.text_path) as handle:
        descriptions = json.load(handle)

    model, diffusion, layers, stats = load_pipeline(config, args.checkpoint, device)
    pointnet = load_pointnet(config.pointnet_checkpoint, device)
    clip_model = load_clip(config.clip_version, device)
    objects = ObjectRepository(
        config.dataset.object_path, config.dataset.get("point_order_path"),
        config.dataset.get("object_up_path"),
    )
    shapes = {}
    for name in np.unique(clips["object_name"]).tolist():
        item = objects.get(str(name))
        shapes[name] = (
            object_condition(pointnet, item, device, config.model.get("object_points", False))[0],
            torch.from_numpy(item["points"]).float().to(device),
            torch.from_numpy(item["top_mask"].astype(bool)).to(device),
        )
    if config.train.get("gpu_data", False):  # same matrix precision as in training
        torch.backends.cuda.matmul.allow_tf32 = True
    guidance = config.sampling.guidance.enabled and not args.no_guidance
    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)

    for repeat in range(args.start_repeat, args.start_repeat + args.repeats):
        started = time.time()
        # Same prompt draws as Text2HOI's eval/generate.py.
        rng = np.random.default_rng(args.seed + repeat)
        prompts = np.array([rng.choice(descriptions[key]) for key in keys])
        noise_seeds = (args.seed + repeat) * 1_000_000 + np.arange(count)
        motion = [
            np.zeros((count, config.dataset.max_nframes, size), dtype=np.float32)
            for size in FEATURES[:3]
        ]
        dmap = np.zeros((count, config.dataset.max_nframes, FEATURES[3]), dtype=np.float16)
        for start in range(0, count, args.batch_size):
            index = np.arange(start, min(start + args.batch_size, count))
            condition, points, top_mask = (
                torch.stack([shapes[name][part] for name in clips["object_name"][index].tolist()])
                for part in range(3)
            )
            result = sample_batch(
                model, diffusion, condition,
                encode_text(clip_model, prompts[index].tolist(), device),
                noise_seeds[index], lengths[index].tolist(),
                [torch.from_numpy(clips[key][index].astype(bool)).to(device)
                 for key in ("is_lhand", "is_rhand")],
                points, top_mask, layers, stats, config.sampling, guidance,
            )
            frames = result[0].shape[1]
            for target, value in zip(motion, result):
                target[index, :frames] = value.cpu().numpy()
            valid = np.arange(frames)[None] < lengths[index][:, None]
            meters = torch.cat(to_meters(result[3], stats), dim=-1).cpu().numpy()
            dmap[index, :frames] = meters * valid[..., None]
        if not all(np.isfinite(value).all() for value in motion):
            raise ValueError("Generated motion contains non-finite values")
        path = output / f"repeat_{repeat:02d}.npz"
        np.savez(
            path, coarse_lhand=motion[0], coarse_rhand=motion[1], obj=motion[2],
            dmap_meters=dmap, nframes=lengths, text=prompts, text_key=keys,
            object_name=clips["object_name"], noise_seed=noise_seeds,
            is_lhand=clips["is_lhand"], is_rhand=clips["is_rhand"],
            info=json.dumps({
                "checkpoint": str(args.checkpoint), "data": str(args.data),
                "seed": args.seed + repeat, "guidance": bool(guidance), "use_gt_length": True,
            }),
        )
        print(f"Saved {path}: {count} clips in {time.time() - started:.0f}s", flush=True)


if __name__ == "__main__":
    main()
