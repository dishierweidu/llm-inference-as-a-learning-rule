"""The adapted network and its evaluator.

The network has 25 parameters: prediction = c + sum_i v_i * max(0, w_i * u + b_i) with eight hidden units.
The evaluator has two operations, loading a complete weight vector and returning the float32 mean squared
error on the 512 adaptation examples. It is the only place where the examples are used.
"""
import math
from pathlib import Path

import numpy as np
import torch

HIDDEN = 8
NAMES = ("network.0.weight", "network.0.bias", "network.2.weight", "network.2.bias")
SCHEMA = {
    "network.0.weight": {"shape": [HIDDEN, 1], "dtype": "torch.float32"},
    "network.0.bias": {"shape": [HIDDEN], "dtype": "torch.float32"},
    "network.2.weight": {"shape": [1, HIDDEN], "dtype": "torch.float32"},
    "network.2.bias": {"shape": [1], "dtype": "torch.float32"},
}
TARGETS = ("A", "B", "C")
SEEDS = (42, 231, 232, 233, 234, 235)
DATA = Path(__file__).resolve().parent.parent / "data"


class Network(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.network = torch.nn.Sequential(torch.nn.Linear(1, HIDDEN), torch.nn.ReLU(), torch.nn.Linear(HIDDEN, 1))

    def forward(self, x):
        return self.network(x)


def initial_network(seed):
    """The initial network of initialization seed `seed`: Kaiming-normal weights, zero biases."""
    torch.manual_seed(seed)
    model = Network()
    for layer in (model.network[0], model.network[2]):
        torch.nn.init.kaiming_normal_(layer.weight, mode="fan_in", nonlinearity="relu")
        torch.nn.init.zeros_(layer.bias)
    return model


def flatten(parameters):
    """Named parameters (nested lists or tensors) to the flat float32 vector: w 0-7, b 8-15, v 16-23, c 24."""
    return np.concatenate([np.asarray(parameters[name], dtype=np.float32).ravel() for name in NAMES])


def unflatten(theta):
    """Flat vector to float32 tensors under their parameter names."""
    theta = torch.from_numpy(np.asarray(theta, dtype=np.float32).copy())
    w, b, v, c = theta.split([HIDDEN, HIDDEN, HIDDEN, 1])
    return {NAMES[0]: w.reshape(HIDDEN, 1), NAMES[1]: b, NAMES[2]: v.reshape(1, HIDDEN), NAMES[3]: c}


def fixed_data(path=None):
    """The fixed examples and initial weight vectors of the study (`data/fixed_data.npz`)."""
    return dict(np.load(path or DATA / "fixed_data.npz"))


class Evaluator:
    """Holds the network and the adaptation examples of one target."""

    def __init__(self, target, data=None, split="val", indices=None):
        data = data if data is not None else fixed_data()
        # The adaptation set is stored under the name "val", the normalization reference set under "train".
        # `split="test"` and `indices` serve the controls of Appendix G (held-out error, fewer examples).
        self.x = torch.from_numpy(np.asarray(data[f"{target}_{split}_x"], dtype=np.float32))
        self.y = torch.from_numpy(np.asarray(data[f"{target}_{split}_y"], dtype=np.float32))
        if indices is not None:
            self.x, self.y = self.x[indices], self.y[indices]
        self.model = Network().eval()
        self.loss_fn = torch.nn.MSELoss()
        self.calls = 0

    def install(self, weights):
        """Load a complete set of float32 tensors. Nothing is clipped, projected, or repaired."""
        current = self.model.state_dict()
        if set(weights) != set(current):
            raise ValueError("Incomplete weights")
        for name, tensor in weights.items():
            if tensor.shape != current[name].shape or tensor.dtype != current[name].dtype or not torch.isfinite(tensor).all():
                raise ValueError("Invalid shape, dtype or value")
        self.model.load_state_dict(weights)

    def install_flat(self, theta):
        self.install(unflatten(theta))

    def parameters(self):
        return {name: value.detach().tolist() for name, value in self.model.state_dict().items()}

    def flat(self):
        return flatten(self.parameters())

    def value(self):
        """Loss of the loaded weights as a tensor attached to the network (used by the gradient baselines)."""
        self.calls += 1
        return self.loss_fn(self.model(self.x), self.y)

    def loss(self):
        """Loss of the loaded weights as a Python float. A non-finite loss is an error; no value is substituted."""
        with torch.no_grad():
            number = float(self.value())
        if not math.isfinite(number):
            raise ValueError("Non-finite objective")
        return number

    def __call__(self, theta):
        self.install_flat(theta)
        return self.loss()
