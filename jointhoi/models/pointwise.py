import math

import torch
from torch import nn

from .condition import FEATURE_DIM, POINTS


class PointwiseMaps(nn.Module):
    """Reads and writes distance maps through each point's position instead of its index.

    A shared network turns every point (coordinates, moving-part flag, height when at rest, pooled shape) into
    ``rank`` weights. They replace the per-index weights of a linear layer, so the result
    does not depend on the order of the points and is defined for any object.
    """

    def __init__(self, latent_dim, rank=512, width=512, frequencies=6):
        super().__init__()
        self.rank = rank
        self.register_buffer("scales", math.pi * 2.0 ** torch.arange(frequencies))
        self.local = nn.Sequential(
            nn.Linear(5 + 6 * frequencies, width), nn.GELU(), nn.Linear(width, width)
        )
        self.weights = nn.Sequential(
            nn.GELU(), nn.Linear(2 * width, width), nn.GELU(), nn.Linear(width, 2 * rank + 2)
        )
        self.shape = nn.Linear(width, latent_dim)
        self.read = nn.Linear(2 * rank, latent_dim)
        self.write = nn.Linear(latent_dim, 2 * rank)

    def encode(self, condition):
        points = condition[:, FEATURE_DIM:FEATURE_DIM + 3 * POINTS].reshape(-1, POINTS, 3)
        top = condition[:, FEATURE_DIM + 3 * POINTS:-3, None]
        height = points @ condition[:, -3:, None]
        waves = (points[..., None] * self.scales).flatten(2)
        local = self.local(torch.cat([points, top, height, waves.sin(), waves.cos()], dim=-1))
        pooled = local.amax(dim=1)
        both = torch.cat([local, pooled[:, None].expand_as(local)], dim=-1)
        read, write, bias = self.weights(both).split((self.rank, self.rank, 2), dim=-1)
        return read, write, bias.transpose(1, 2), self.shape(pooled)

    def read_maps(self, maps, read):
        batch, frames = maps.shape[:2]
        hands = maps.reshape(batch, frames * 2, POINTS)
        return self.read((hands @ read / math.sqrt(POINTS)).reshape(batch, frames, -1))

    def write_maps(self, latent, write, bias):
        batch, frames = latent.shape[:2]
        hands = self.write(latent).reshape(batch, frames * 2, self.rank)
        maps = (hands @ write.transpose(1, 2) / math.sqrt(self.rank)).reshape(batch, frames, 2, POINTS)
        return (maps + bias[:, None]).flatten(2)
