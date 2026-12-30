import pickle
from pathlib import Path

import numpy as np


class ObjectRepository:
    """Reader for the processed object point-cloud pickle used by Text2HOI.

    ``order_path`` (``scripts/order_points.py``) reorders every object's points. Distance
    maps in the archives keep the stored order; ``orders[name]`` converts them.
    ``up_path`` (``scripts/object_up.py``) adds each object's resting "up" direction.
    """

    def __init__(self, path, order_path=None, up_path=None):
        self.path = Path(path)
        self.orders = None
        if order_path:
            with np.load(order_path) as archive:
                self.orders = dict(zip(archive["names"].tolist(), archive["order"]))
        self.ups = None
        if up_path:
            with np.load(up_path) as archive:
                self.ups = dict(zip(archive["names"].tolist(), archive["up"]))
        with self.path.open("rb") as handle:
            data = pickle.load(handle)

        self.object_names = data["object_name"]
        self.point_clouds = data["obj_pcs"]
        self.normals = data["obj_pc_normals"]
        self.point_sets = data["point_sets"]
        self.mesh_paths = data.get("obj_path", {})
        self.top_masks = data.get("obj_pc_top")

    def get(self, object_name):
        if isinstance(object_name, int):
            object_name = self.object_names[object_name]
        if object_name not in self.point_clouds:
            choices = ", ".join(map(str, sorted(self.point_clouds)[:10]))
            raise KeyError(f"Unknown object '{object_name}'. Example available objects: {choices}")

        result = {
            "name": object_name,
            "point_set": self.point_sets[object_name].copy(),
            "points": self.point_clouds[object_name].copy(),
            "normals": self.normals[object_name].copy(),
            "mesh_path": self.mesh_paths.get(object_name),
            "top_mask": None,
        }
        if self.top_masks is not None:
            result["top_mask"] = self.top_masks[object_name].copy()
        result["up"] = (
            np.zeros(3, dtype=np.float32) if self.ups is None else self.ups[object_name].copy()
        )
        if self.orders is not None:
            order = self.orders[object_name]
            for key in ("point_set", "points", "normals", "top_mask"):
                if result[key] is not None:
                    result[key] = result[key][order]
        return result
