"""Targets A, B and C, their fixed examples, and the six initial networks.

    python targets.py            regenerate everything and compare it with data/fixed_data.npz and data/targets.json
    python targets.py --export D write fixed_data.npz and targets.json to directory D

Arithmetic: PyTorch on the CPU, float32, one thread. The arrays in `data/` are the ones the experiments used.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from network import DATA, SEEDS, flatten, initial_network

TARGET_SEEDS = {"A": 620101, "B": 620102, "C": 620103}
SPLITS = (("train", 4096), ("val", 512), ("test", 512))    # normalization reference, adaptation, held-out test
NOISE = 0.03


def coefficients(target, seed):
    rng = torch.Generator().manual_seed(seed + 7956)
    if target == "A":                                         # piecewise linear, nine knots, heights smoothed twice
        heights = torch.randn(9, generator=rng)
        for _ in range(2):
            smoothed = heights.clone()
            smoothed[1:-1] = .25 * heights[:-2] + .5 * heights[1:-1] + .25 * heights[2:]
            heights = smoothed
        return {"knots": torch.linspace(-1, 1, 9), "heights": heights}
    if target == "B":                                         # six sinusoids with integer frequencies 1 to 7
        return {"k": torch.randint(1, 8, (6,), generator=rng).float(),
                "a": .35 * torch.randn(6, generator=rng),
                "b": .35 * torch.randn(6, generator=rng),
                "phase": torch.rand(6, generator=rng) * 2 * torch.pi,
                "d": .1 * torch.randn(1, generator=rng)}
    if target != "C":
        raise ValueError(target)
    return {"u": 1.2 * torch.randn(1, 12, generator=rng),     # tanh network with twelve hidden units
            "b": .4 * torch.randn(12, generator=rng),
            "v": torch.randn(12, 1, generator=rng) / (12 ** .5),
            "d": .1 * torch.randn(1, generator=rng)}


def raw_target(target, p, x):
    if target == "A":
        k, h = p["knots"], p["heights"]
        xs = x.squeeze(-1)
        i = torch.bucketize(xs, k).clamp(1, 8)
        fraction = (xs - k[i - 1]) / (k[i] - k[i - 1]).clamp_min(1e-6)
        return (h[i - 1] + fraction * (h[i] - h[i - 1])).unsqueeze(1)
    if target == "B":
        angle = p["k"] * (x * torch.pi) + p["phase"]
        return (p["a"] * torch.sin(angle) + p["b"] * torch.cos(angle)).sum(1, keepdim=True) + p["d"]
    return torch.tanh(x @ p["u"] + p["b"]) @ p["v"] + p["d"]


def instance(target):
    """Coefficients, normalization constants and the three example sets of one target."""
    seed = TARGET_SEEDS[target]
    p = coefficients(target, seed)
    rng = torch.Generator().manual_seed(seed + 1000)
    data = {}
    for split, count in SPLITS:
        x = torch.rand(count, 1, generator=rng) * 2 - 1
        raw = raw_target(target, p, x)
        if split == "train":
            mu, sigma = raw.mean(), raw.std(unbiased=False).clamp_min(1e-6)
        y = (raw - mu) / sigma + torch.randn(raw.shape, generator=rng) * NOISE
        data[split + "_x"], data[split + "_y"] = x, y
    return p, mu, sigma, data


def generate():
    torch.set_num_threads(1)
    torch.set_default_dtype(torch.float32)
    data, constants = {}, {}
    for target, seed in TARGET_SEEDS.items():
        p, mu, sigma, arrays = instance(target)
        constants[target] = dict(task_seed=seed, coefficient_seed=seed + 7956, sample_seed=seed + 1000,
                                 mu=mu.item(), sigma=sigma.item(), **{k: v.tolist() for k, v in p.items()})
        data.update({target + "_" + k: v.numpy() for k, v in arrays.items()})
    for seed in SEEDS:
        data[f"init_{seed}"] = flatten(initial_network(seed).state_dict())
    return data, constants


def compare(data, constants):
    """Number of regenerated arrays that equal the archived ones bit for bit, and the largest deviation of the rest."""
    archived, exact, worst = np.load(DATA / "fixed_data.npz"), 0, 0.0
    assert set(archived.files) == set(data)
    for name in data:
        if np.array_equal(data[name], archived[name]):
            exact += 1
        else:
            worst = max(worst, float(np.abs(data[name] - archived[name]).max()))
    same_constants = constants == json.loads((DATA / "targets.json").read_text())
    return exact, len(data), worst, same_constants


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--export", type=Path)
    args = parser.parse_args()
    data, constants = generate()
    if args.export:
        args.export.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(args.export / "fixed_data.npz", **data)
        (args.export / "targets.json").write_text(json.dumps(constants, indent=2) + "\n")
    else:
        exact, total, worst, same = compare(data, constants)
        print(f"{exact} of {total} arrays equal data/fixed_data.npz bit for bit; largest deviation of the others {worst:.3g}")
        print("coefficients and normalization constants equal data/targets.json:", same)
