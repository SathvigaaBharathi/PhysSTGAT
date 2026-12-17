"""Fold-specific epistemic uncertainty and full-model expected gradients."""
import numpy as np
import torch
from torch import nn


def mc_head(model, latent, draws=50):
    model.head[2].train()
    predictions = model.head(latent.expand(draws, -1, -1)).squeeze(-1)
    model.head[2].eval()
    return predictions


def basin(model, dataset, mean, sd):
    rows, cols = dataset.dem.shape
    weights = np.exp(-((np.arange(50) - 24.5)**2) / (2 * 12.5**2))
    weights = weights[:, None] * weights
    accum = np.zeros((3, rows, cols), dtype=np.float64)
    total_weight = np.zeros((rows, cols), dtype=np.float64)
    starts = lambda length: [*range(0, length-50, 25), length-50]
    with torch.inference_mode():
        for r in starts(rows):
            for c in starts(cols):
                patch = dataset.patch(r, r+50, c, c+50)
                latent = model.latent(*patch[:3], days=[0, 28])
                endpoints = model.head(latent).squeeze(-1).T.reshape(2, 50, 50).numpy()
                endpoints = endpoints * sd + mean
                draws = mc_head(model, latent[:, -1], 50)
                # Variance of a Gaussian-weighted sum of independently drawn tile estimates.
                variance = draws.var(dim=0, unbiased=False).reshape(50, 50).numpy() * sd**2
                region = np.s_[r:r+50, c:c+50]
                accum[:2, region[0], region[1]] += weights * endpoints
                accum[2][region] += weights**2 * variance
                total_weight[region] += weights
    return (accum[:2] / total_weight).astype(np.float32), (np.sqrt(accum[2]) / total_weight).astype(np.float32)


class TargetWrapper(nn.Module):
    """Run the complete model on the target's exact one-hop receptive field."""
    def __init__(self, model, edges, attrs, target):
        super().__init__()
        self.model = model
        self.edges = edges
        self.attrs = attrs
        self.target = target

    def forward(self, inputs):
        batches, nodes, days, channels = inputs.shape
        edges = (self.edges[:, None] + torch.arange(batches)[None, :, None] * nodes).flatten(1)
        attrs = self.attrs.repeat(batches, 1)
        y = self.model(inputs.reshape(batches*nodes, days, channels), edges, attrs, days=[28])
        return y.reshape(batches, nodes)[:, self.target:self.target+1]


def explain(model, dataset, train, held, sd, seed):
    import shap

    results = []
    for index in held:
        x, edges, attrs, _, local = dataset.station_patch(index, 50)
        target = dataset.target_index(index, local)
        incoming = edges[1] == target
        sources = edges[0, incoming]
        nodes = torch.cat((torch.tensor([target]), sources))
        star_edges = torch.stack((torch.arange(1, len(nodes)), torch.zeros(len(sources), dtype=torch.long)))
        wrapper = TargetWrapper(model, star_edges, attrs[incoming], 0)
        example = x[nodes][None]
        # Training-well feature trajectories, broadcast over the fixed target graph.
        bg = dataset.x[dataset.nodes[train]].unsqueeze(1).expand(-1, len(nodes), -1, -1).contiguous()
        with torch.no_grad():
            torch.testing.assert_close(wrapper(example)[0, 0], model(x, edges, attrs, days=[28])[target, 0])
        values = shap.GradientExplainer(wrapper, bg, batch_size=8).shap_values(example, nsamples=64, rseed=seed)
        if isinstance(values, list):
            values = values[0]
        values = np.asarray(values).reshape(len(nodes), 29, 13) * sd
        results.append(values.sum(axis=0))
    return np.stack(results)
