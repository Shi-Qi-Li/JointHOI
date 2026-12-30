import pickle
from pathlib import Path

import numpy as np
import torch

from .dataset import _fallback_prompt, normalize_point_cloud


class GPUBatches:
    """Endless batches equal to ``ProcessedHOIDataset``'s, with all data on the GPU.

    Supports front-cropped ARCTIC archives. Descriptions are encoded once up front, so
    ``batch["text"]`` holds text features instead of strings.
    """

    def __init__(self, dataset, batch_size, balance_weights_path, device, encode):
        if dataset.name != "arctic" or dataset.random_start:
            raise NotImplementedError("Only ARCTIC archives without random_start are supported")
        self.batch_size, self.device = batch_size, device
        data, length = dataset.data, dataset.max_nframes
        count = len(dataset)
        self.length = length

        def put(array):
            return torch.from_numpy(np.ascontiguousarray(array)).to(device)

        nframes = np.minimum(data["nframes"], length)
        valid = np.arange(length)[None] < nframes[:, None]
        self.valid = put(valid)
        self.hands = {
            side: put(data[f"is_{side}"].astype(bool)) for side in ("lhand", "rhand")
        }
        motion = {
            "x_lhand": data["x_lhand"][:, :length],
            "x_rhand": data["x_rhand"][:, :length],
            "x_obj": np.concatenate(
                [data["x_obj"][:, :length], data["x_obj_angle"][:, :length].reshape(count, -1, 1)],
                axis=-1,
            ),
        }
        self.motion = {key: put(value.astype(np.float32)) for key, value in motion.items()}
        self.raw = {
            side: put(data[f"{side}_min_dist_raw"][:, :length].astype(np.float32))
            for side in ("lhand", "rhand")
        }
        self.range = {
            "lhand": (dataset.ldmap_min, max(dataset.ldmap_max - dataset.ldmap_min, 1e-8)),
            "rhand": (dataset.rdmap_min, max(dataset.rdmap_max - dataset.rdmap_min, 1e-8)),
        }

        names, objects = np.unique(data[dataset_key(dataset)].astype(str), return_inverse=True)
        self.object = put(objects.astype(np.int64))
        items = [dataset.object_repository.get(name) for name in names.tolist()]
        clouds = [normalize_point_cloud(item["points"]) for item in items]
        self.points = put(np.stack([cloud[0] for cloud in clouds]).astype(np.float32))
        self.centroid = put(np.stack([cloud[1] for cloud in clouds]).astype(np.float32))
        self.scale = put(np.array([cloud[2] for cloud in clouds], dtype=np.float32))
        self.top = put(np.stack([item["top_mask"] for item in items]).astype(np.float32))
        self.up = put(np.stack([item["up"] for item in items]).astype(np.float32))
        orders = dataset.object_repository.orders
        self.order = None if orders is None else put(np.stack([orders[n] for n in names.tolist()]))

        prompts = [
            _fallback_prompt(*row).capitalize() for row in zip(
                data["action_name"].astype(str), dataset.text_object_names.astype(str),
                data["is_lhand"].astype(bool), data["is_rhand"].astype(bool),
            )
        ]
        keys = sorted(set(prompts))
        lines = [dataset.text_descriptions.get(key) or [key] for key in keys]
        flat = [line for group in lines for line in group]
        self.text = torch.cat([encode(flat[i:i + 256]) for i in range(0, len(flat), 256)])
        sizes = np.array([len(group) for group in lines])
        index = {key: row for row, key in enumerate(keys)}
        rows = np.array([index[prompt] for prompt in prompts])
        self.text_start = put((np.cumsum(sizes) - sizes)[rows])
        self.text_count = put(sizes[rows])

        weights = np.ones(count)
        if balance_weights_path is not None:
            with Path(balance_weights_path).open("rb") as handle:
                weights = np.asarray(pickle.load(handle), dtype=np.float64)
        if len(weights) != count:
            raise ValueError(f"{len(weights)} sampling weights for {count} clips")
        self.cumulative = put(np.cumsum(weights) / weights.sum())
        self.weights, self.source = weights, data.get("source")

    def only_arctic(self):
        """Draw no more hoi_gen clips."""
        weights = self.weights * (1.0 if self.source is None else self.source == "arctic")
        self.cumulative = torch.from_numpy(np.cumsum(weights) / weights.sum()).to(self.device)

    def __iter__(self):
        return self

    def __next__(self):
        draw = torch.rand(self.batch_size, device=self.device, dtype=torch.float64)
        rows = torch.searchsorted(self.cumulative, draw, right=True)
        return self.batch(rows.clamp_max(len(self.cumulative) - 1))

    def batch(self, rows, text=None):
        valid, result = self.valid[rows], {}
        maps = []
        objects = self.object[rows]
        for side in ("lhand", "rhand"):
            used = self.hands[side][rows]
            low, span = self.range[side]
            raw = self.raw[side][rows] * valid[..., None]
            if self.order is not None:
                raw = raw.gather(2, self.order[objects][:, None].expand(-1, self.length, -1))
            scaled = (2.0 * (raw - low) / span - 1.0).clamp(-1.0, 1.0)
            maps.append(scaled * used[:, None, None])
            result[f"x_{side}"] = self.motion[f"x_{side}"][rows] * used[:, None, None]
            result[f"valid_mask_{side}"] = valid & used[:, None]
        pick = torch.rand(len(rows), device=self.device, dtype=torch.float64)
        lines = self.text_start[rows] + (pick * self.text_count[rows]).long()
        result.update(
            x_obj=self.motion["x_obj"][rows], x_dmap=torch.cat(maps, dim=-1),
            valid_mask_obj=valid, normalized_obj_pc=self.points[objects],
            obj_scale=self.scale[objects], obj_cent=self.centroid[objects],
            obj_top=self.top[objects], obj_up=self.up[objects], text=self.text[lines],
        )
        return result


def dataset_key(dataset):
    return "object_name" if "object_name" in dataset.data else "obj_name"
