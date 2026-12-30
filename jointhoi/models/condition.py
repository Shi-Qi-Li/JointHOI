import torch

POINTS = 1024
FEATURE_DIM = 1092  # PointNet feature of the first point (1088), scale, centroid


def condition_dim(object_points=False):
    return FEATURE_DIM + (4 * POINTS + 3 if object_points else 0)


@torch.no_grad()
def build_condition(pointnet, points, scale, centroid, top=None, up=None, object_points=False):
    """Object condition ``[B, condition_dim]``.

    With ``object_points`` the normalised coordinates of all points, their moving-part
    flags and the object's resting "up" (zero if unknown) follow the PointNet feature,
    which on its own locates only the first point.
    """
    features = pointnet(points)
    if features.ndim == 3:
        features = features[:, 0]
    if scale.ndim == 1:
        scale = scale[:, None]
    parts = [features, scale, centroid]
    if object_points:
        parts += [points.flatten(1), top.to(points.dtype), up.to(points.dtype)]
    return torch.cat(parts, dim=-1)
