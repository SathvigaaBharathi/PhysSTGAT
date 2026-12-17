"""Corrected slope-conditioned attention and the published SOTA objective."""
import numpy as np
import torch
from torch import nn
from torch_geometric.utils import softmax

OFFSETS = [(r, c) for r in (-1, 0, 1) for c in (-1, 0, 1) if (r, c) != (0, 0)]


def downhill(dem, pixel):
    height, width = dem.shape
    grid = np.arange(dem.size).reshape(dem.shape)
    sources, destinations, attributes = [], [], []
    for dr, dc in OFFSETS:
        src = np.s_[max(-dr, 0):min(height, height-dr), max(-dc, 0):min(width, width-dc)]
        dst = np.s_[max(dr, 0):min(height, height+dr), max(dc, 0):min(width, width+dc)]
        drop = dem[src] - dem[dst]
        keep = drop > 0
        dz = drop[keep]
        sources.append(grid[src][keep])
        destinations.append(grid[dst][keep])
        attributes.append(np.column_stack((dz, dz / (pixel * np.hypot(dr, dc)))))
    return (torch.from_numpy(np.stack([np.concatenate(sources), np.concatenate(destinations)])),
            torch.tensor(np.concatenate(attributes), dtype=torch.float32))


class Model(nn.Module):
    def __init__(self, conditioned=True):
        super().__init__()
        self.conditioned = conditioned
        self.gru = nn.GRU(13, 64, batch_first=True)
        self.project = nn.Linear(64, 64, bias=False)
        self.score = nn.Linear(18, 1)
        self.norm = nn.LayerNorm(64)
        self.head = nn.Sequential(nn.Linear(64, 32), nn.LeakyReLU(0.1),
                                  nn.Dropout(0.10), nn.Linear(32, 1))

    def spatial(self, states, edges, attr):
        # states [nodes, days, features]. Normalize attention per destination.
        n, t, _ = states.shape
        src, dst = edges
        loops = torch.arange(n)
        src = torch.cat((src, loops))
        dst = torch.cat((dst, loops))
        heads = self.project(states).reshape(n, t, 8, 8)
        target_w, source_w, edge_w = self.score.weight[0].split([8, 8, 2])
        logits = (heads @ target_w)[dst] + (heads @ source_w)[src] + self.score.bias
        if self.conditioned:
            edge_score = torch.cat((attr @ edge_w, torch.zeros(n)))
            logits = logits + edge_score[:, None, None]
        weights = softmax(nn.functional.leaky_relu(logits, 0.2), dst, num_nodes=n)
        messages = weights[..., None] * heads[src]
        aggregate = torch.zeros_like(heads).index_add_(0, dst, messages).flatten(2)
        return self.norm(states + aggregate)

    def latent(self, x, edges, attr, days=None):
        h, _ = self.gru(x)
        if days is not None:
            h = h[:, days]
        return self.spatial(h, edges, attr)

    def forward(self, x, edges, attr, days=None):
        return self.head(self.latent(x, edges, attr, days)).squeeze(-1)


def objective(pred, edges, attr, fields, selected, y_train, mean, std, epoch, terms):
    z, ks, sy, phi = fields
    final = pred[:, -1] * std + mean
    dh = (pred[:, 0] - pred[:, -1]) * std
    src, dst = edges
    warm = min(1, epoch / 15)
    loss = pred.sum() * 0
    if len(selected):
        loss = loss + 150 * nn.functional.mse_loss(pred[selected, -1], y_train)
    if terms[0] and warm:
        loss = loss + 3 * warm * (sy * dh.relu() - phi).abs().mean()
    if terms[1] and len(src) and warm:
        head = z - final
        loss = loss + 1.5 * warm * (-(head[src] - head[dst]) * ks[src] * attr[:, 1]).relu().mean()
    if terms[2]:
        loss = loss + pred.diff(dim=1).square().mean()
    return loss
