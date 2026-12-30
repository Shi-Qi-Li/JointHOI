"""Train the PointNet object encoder on the clips of a JointHOI config.

Text2HOI's recipe (``train/train_contact_estimator.py``): PointNet is trained together
with a conditional VAE that predicts, from the object points and the prompt, which
points come within 2 cm of a hand joint during the clip. Same networks, losses,
optimizer, batch size, prompt-balanced sampling and augmentation. The clips, objects,
prompts and sampling weights are the config's, so the encoder sees exactly the data the
motion model is trained on, and no held-out object.

    python scripts/train_pointnet.py --config configs/arctic_fold.yaml \
        --output outputs/pointnet_foldC_arctic/pointfeat.pth fold=C
"""

import argparse
import json
import math
import pickle
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from omegaconf import OmegaConf

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from jointhoi.data.dataset import _fallback_prompt
from jointhoi.data.objects import ObjectRepository
from jointhoi.guidance.contact_inner import transform_object
from jointhoi.models import PointNetfeat, build_mano
from jointhoi.models.pointnet import PointNetLatent
from jointhoi.models.text import encode_text, load_clip
from jointhoi.utils.rotation import rot6d_to_axis_angle

FINGERTIPS = (317, 445, 673, 556, 745)  # MANO vertices Text2HOI adds to the 16 joints
CONTACT = 0.02
ITERATIONS = 10000  # samples per prompt, Text2HOI's contact.iteration


class ContactEstimator(nn.Module):
    """Text2HOI's contact CVAE. ``condition`` is [scale, PointNet features, text] per point."""

    def __init__(self, latent_dim=64, condition_dim=1 + 1088 + 512, widths=(512, 256, 128)):
        super().__init__()
        self.encoder = PointNetLatent(latent_dim * 2, feature_transform=False, in_dim=4)
        self.latent_dim = latent_dim
        layers, width = [], latent_dim + condition_dim
        for next_width in widths:
            layers += [nn.Linear(width, next_width), nn.LeakyReLU(0.2)]
            width = next_width
        self.decoder = nn.Sequential(*layers, nn.Linear(width, 1), nn.Sigmoid())

    def decode(self, latent, condition):
        latent = latent[:, None].expand(-1, condition.shape[1], -1)
        return self.decoder(torch.cat([latent, condition], dim=-1))[..., 0]

    def forward(self, points, contact, condition):
        encoded = self.encoder(torch.cat([points, contact[..., None]], dim=-1))
        mean, log_variance = encoded.chunk(2, dim=1)
        latent = mean + torch.randn_like(mean) * (0.5 * log_variance).exp()
        return self.decode(latent, condition), mean, log_variance


@torch.no_grad()
def contact_labels(data, objects, layers, device, batch_frames=4096):
    """[N, 1024] bool: the object point comes within 2 cm of an active hand's joint."""
    length = data["x_obj"].shape[1]
    valid = np.arange(length)[None] < data["nframes"][:, None]
    labels = torch.zeros(len(valid), 1024, dtype=torch.bool, device=device)
    for name in np.unique(data["object_name"]):
        item = objects.get(str(name))
        points = torch.from_numpy(item["points"]).float().to(device)
        top = torch.from_numpy(item["top_mask"].astype(bool)).to(device)
        rows, frames = np.nonzero(valid & (data["object_name"] == name)[:, None])
        for start in range(0, len(rows), batch_frames):
            index = rows[start:start + batch_frames], frames[start:start + batch_frames]
            clip = torch.from_numpy(index[0]).to(device)
            pose = np.concatenate([data["x_obj"][index], data["x_obj_angle"][index]], axis=-1)
            anchors = transform_object(points, torch.from_numpy(pose).to(device), "arctic", top)
            for side, layer in layers.items():
                motion = torch.from_numpy(data[f"x_{side}"][index]).to(device)
                angles = rot6d_to_axis_angle(motion[:, 3:]).reshape(len(motion), 48)
                hand = layer(
                    betas=torch.zeros((len(motion), 10), device=device),
                    global_orient=angles[:, :3], hand_pose=angles[:, 3:],
                )
                joints = torch.cat([hand.joints[:, :16], hand.vertices[:, FINGERTIPS]], dim=1)
                touched = (torch.cdist(anchors, joints + motion[:, None, :3]) < CONTACT).any(dim=-1)
                touched &= torch.from_numpy(data[f"is_{side}"][index[0]] == 1).to(device)[:, None]
                labels.index_put_((clip,), touched, accumulate=True)
    return labels


def rotation_about(axis, degrees):
    c, s = torch.cos(torch.deg2rad(degrees)), torch.sin(torch.deg2rad(degrees))
    a, b = [i for i in range(3) if i != axis]
    result = torch.eye(3, device=degrees.device).repeat(len(degrees), 1, 1)
    sign = -1 if axis == 1 else 1
    result[:, a, a], result[:, b, b] = c, c
    result[:, a, b], result[:, b, a] = -sign * s, sign * s
    return result


def augment(points):
    """Random size (+-20%) and turn (+-15 degrees about each axis), as Text2HOI."""
    count, device = len(points), points.device
    x, y, z = (rotation_about(i, 30 * torch.rand(count, device=device) - 15) for i in range(3))
    scale = 0.8 + 0.4 * torch.rand(count, 1, 1, device=device)
    return scale * points @ (z @ y @ x).transpose(1, 2)


def normalize(points):
    centered = points - points.mean(dim=1, keepdim=True)
    scale = centered.norm(dim=-1).amax(dim=1)
    return centered / scale[:, None, None], scale


class Clips:
    """Contact labels, object points and encoded prompts of an archive, on the GPU."""

    def __init__(self, path, dataset, objects, layers, clip_model, texts, device):
        with np.load(path, allow_pickle=True) as archive:
            keys = ("x_lhand", "x_rhand", "x_obj", "x_obj_angle", "is_lhand", "is_rhand",
                    "object_name", "action_name", "nframes")
            data = {key: archive[key] for key in keys}
            names = archive["text_object"] if "text_object" in archive.files else data["object_name"]
        self.contact = contact_labels(data, objects, layers, device)
        unique, self.object = np.unique(data["object_name"], return_inverse=True)
        self.points = torch.from_numpy(
            np.stack([objects.get(str(name))["points"][:1024] for name in unique])
        ).float().to(device)
        keys = [
            _fallback_prompt(*row).capitalize()
            for row in zip(data["action_name"], names, data["is_lhand"], data["is_rhand"])
        ]
        self.prompts, self.prompt = np.unique(keys, return_inverse=True)
        lines = [line for key in self.prompts for line in texts[key]]
        self.text = torch.cat([
            encode_text(clip_model, lines[start:start + 512], device)
            for start in range(0, len(lines), 512)
        ])
        counts = np.array([len(texts[key]) for key in self.prompts])
        self.first, self.count = np.concatenate([[0], counts.cumsum()[:-1]]), counts

    def __len__(self):
        return len(self.prompt)

    def batch(self, rows, rng, training):
        points = self.points[self.object[rows]]
        points, scale = normalize(augment(points) if training else points)
        prompt = self.prompt[rows]
        text = self.text[self.first[prompt] + rng.integers(self.count[prompt])]
        return points, scale, text, self.contact[rows].float()


def condition(pointnet, points, scale, text):
    count = points.shape[1]
    return torch.cat([
        scale[:, None, None].expand(-1, count, -1), pointnet(points),
        text[:, None].expand(-1, count, -1),
    ], dim=-1)


@torch.no_grad()
def evaluate(pointnet, estimator, clips, rng, batch_size=256):
    """Mean IoU of the predicted (latent from the prior) and the real contact points."""
    pointnet.eval(), estimator.eval()
    scores = []
    for start in range(0, len(clips), batch_size):
        rows = np.arange(start, min(start + batch_size, len(clips)))
        points, scale, text, contact = clips.batch(rows, rng, training=False)
        latent = torch.randn(len(rows), estimator.latent_dim, device=points.device)
        predicted = estimator.decode(latent, condition(pointnet, points, scale, text)) > 0.5
        real = contact > 0.5
        scores.append((predicted & real).sum(1) / (predicted | real).sum(1).clamp_min(1))
    pointnet.train(), estimator.train()
    return torch.cat(scores).cpu().numpy()


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", required=True)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--steps", type=int, help="Default: 10,000 samples per prompt, as Text2HOI")
    parser.add_argument("--test-data", help="Archive of unseen objects, for the final report only")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("overrides", nargs="*")
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    config = OmegaConf.merge(OmegaConf.load(args.config), OmegaConf.from_dotlist(args.overrides))
    dataset, device = config.dataset, torch.device(config.device)
    torch.manual_seed(config.seed)
    rng = np.random.default_rng(config.seed)

    objects = ObjectRepository(dataset.object_path)
    layers = {
        side: build_mano(config.mano_path, side == "rhand", dataset.flat_hand).to(device)
        for side in ("lhand", "rhand")
    }
    clip_model = load_clip(config.clip_version, device)
    texts = json.loads(Path(dataset.text_path).read_text())
    shared = dataset, objects, layers, clip_model, texts, device
    clips = Clips(dataset.data_path, *shared)
    with open(dataset.balance_weights_path, "rb") as handle:
        weights = np.asarray(pickle.load(handle))
    weights = torch.from_numpy(weights / weights.sum())
    steps = args.steps or math.ceil(ITERATIONS * len(clips.prompts) / args.batch_size)
    print(f"{len(clips)} clips, {len(clips.points)} objects, {len(clips.prompts)} prompts, "
          f"{clips.contact.float().sum(1).mean():.0f} contact points per clip, {steps} steps", flush=True)

    pointnet = PointNetfeat(global_feat=False, feature_transform=False, in_dim=3).to(device)
    estimator = ContactEstimator().to(device)
    optimizer = torch.optim.AdamW([*estimator.parameters(), *pointnet.parameters()], lr=args.lr)
    started, running = time.time(), 0.0
    for step in range(1, steps + 1):
        rows = torch.multinomial(weights, args.batch_size, replacement=True).numpy()
        points, scale, text, contact = clips.batch(rows, rng, training=True)
        predicted, mean, log_variance = estimator(
            points, contact, condition(pointnet, points, scale, text)
        )
        reconstruction = F.binary_cross_entropy(predicted, contact, reduction="sum")
        divergence = -0.5 * (1 + log_variance - mean.square() - log_variance.exp()).sum()
        dice = 1 - 2 * (predicted * contact).sum() / (predicted.sum() + contact.sum())
        loss = reconstruction + divergence + dice
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        running += loss.detach()
        if step % 1000 == 0 or step == steps:
            print(f"step={step}/{steps} loss={float(running) / ((step - 1) % 1000 + 1):.0f} "
                  f"({step / (time.time() - started):.0f} steps/s)", flush=True)
            running = 0.0
            if not math.isfinite(loss.item()):
                raise ValueError("Loss is not finite")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"model": pointnet.state_dict(), "steps": steps}, args.output)
    print(f"contact IoU on training clips: {evaluate(pointnet, estimator, clips, rng).mean():.3f}")
    if args.test_data:
        test = Clips(args.test_data, *shared)
        scores = evaluate(pointnet, estimator, test, rng)
        print(f"contact IoU on {args.test_data}: {scores.mean():.3f}")
    print(f"Saved {args.output}")


if __name__ == "__main__":
    main()
