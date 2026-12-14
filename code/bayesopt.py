"""Bayesian optimization on the 18 starts (Section 4.3, Appendices C and G).

    python bayesopt.py --method turbo --target A --seed 42 [--half-width 3] [--design N] [--replicate K]
                       [--budget 1401] [--out FILE.npz]

Both methods start from the same initial network as every other method, query the same evaluator, and count
every objective call toward the budget, the initial network included.

Domain. Bayesian optimization needs a bounded domain. It is the box of the given half-width around the initial
network in every coordinate, scaled to the unit cube. The comparison of Section 4.3 uses half-width 3;
Appendix G reports half-widths 6, 3 and 1.5.

Modeled quantity. The Gaussian process models log10 of the loss, standardized at every iteration.

turbo  TuRBO-1 (Eriksson et al., 2019) with the hyperparameters of its reference implementation for batch size
       1: an initial design of 2d = 50 points (the initial network and 49 scrambled Sobol points), a Matern-5/2
       ARD kernel trained with 50 Adam steps from the reference initial values at every iteration, Thompson
       sampling over min(100 d, 5000) = 2,500 candidates in the trust region, perturbation probability
       min(20/d, 1), side length 0.8 at the start, doubled after 3 successes, halved after max(4, d) = 25
       failures, and a restart with a new initial design when the side falls below 0.5^7.
gpbo   Gaussian-process Bayesian optimization with log expected improvement and the defaults of BoTorch (RBF
       ARD kernel with the dimension-scaled lengthscale prior of Hvarfner et al., 2024). The initial design
       has 10 points (the initial network and 9 scrambled Sobol points). The acquisition function is
       maximized from 8 restarts chosen among 1,024 raw samples that include perturbations of the best
       points. Hyperparameters are refitted at every iteration up to 200 evaluations, every 5 iterations up
       to 600, and every 10 afterwards, always from the previous values.

Each run has one generator seed, fixed by the method, the target and the initialization seed; `--replicate`
offsets it. The run on a prefix of the budget equals the prefix of the full run.
"""
import argparse
import os
import warnings

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "1")

import numpy as np
import torch

from network import Evaluator, fixed_data

D, BUDGET, DT = 25, 1401, torch.float64
METHODS = ("turbo", "gpbo")                                   # the order enters the generator seeds
HALF_WIDTH = 3.0                                              # the configuration of Section 4.3
DESIGN = {"turbo": 2 * D, "gpbo": 10}                         # points of the initial design

CONFIG = {
    "turbo": {"candidates": min(100 * D, 5000), "perturbation_probability": min(20.0 / D, 1.0),
              "length": 0.8, "length_min": 0.5 ** 7, "length_max": 1.6, "successes": 3, "failures": max(4, D),
              "improvement": 1e-3, "training_steps": 50, "learning_rate": 0.1,
              "lengthscale": (0.005, 2.0, 0.5), "outputscale": (0.05, 20.0, 1.0), "noise": (5e-4, 0.2, 0.005)},
    "gpbo": {"restarts": 8, "raw_samples": 1024, "refit_every_iteration_until": 200,
             "refit_every_5_until": 600, "refit_afterwards_every": 10},
}


class BudgetExhausted(Exception):
    pass


class Problem:
    """The evaluator of one start behind the unit cube; records every call."""

    def __init__(self, target, seed, half_width, budget, data=None):
        data = data if data is not None else fixed_data()
        self.evaluator = Evaluator(target, data)
        self.initial = np.asarray(data[f"init_{seed}"], dtype=np.float32)
        self.lower = self.initial.astype(np.float64) - half_width
        self.width = 2.0 * half_width
        self.budget, self.states, self.losses = budget, [], []

    def full(self):
        return len(self.losses) >= self.budget

    def unit(self, theta):
        # float32 rounding can place a boundary point a few 1e-8 outside the unit cube; the models see it clipped
        return np.clip((np.asarray(theta, dtype=np.float64) - self.lower) / self.width, 0.0, 1.0)

    def evaluate(self, theta):
        """Loss of a float32 weight vector; returns its unit-cube coordinates and the loss."""
        if self.full():
            raise BudgetExhausted
        theta = np.asarray(theta, dtype=np.float32)
        value = self.evaluator(theta)                         # a non-finite loss raises
        self.states.append(theta.copy()); self.losses.append(value)
        return self.unit(theta), value

    def evaluate_unit(self, u):
        return self.evaluate(self.lower + np.clip(np.asarray(u, dtype=np.float64), 0.0, 1.0) * self.width)


def sobol(n, seed):
    return torch.quasirandom.SobolEngine(D, scramble=True, seed=seed).draw(n).to(DT).numpy()


# ---------------------------------------------------------------------------------------------- TuRBO-1
def turbo_gp(X, y):
    """The Gaussian process of the reference implementation: constant mean, scaled Matern-5/2 ARD kernel."""
    import gpytorch
    from gpytorch.constraints import Interval
    cfg = CONFIG["turbo"]

    class GP(gpytorch.models.ExactGP):
        def __init__(self, train_x, train_y, likelihood):
            super().__init__(train_x, train_y, likelihood)
            self.mean_module = gpytorch.means.ConstantMean()
            base = gpytorch.kernels.MaternKernel(nu=2.5, ard_num_dims=D, lengthscale_constraint=Interval(*cfg["lengthscale"][:2]))
            self.covar_module = gpytorch.kernels.ScaleKernel(base, outputscale_constraint=Interval(*cfg["outputscale"][:2]))

        def forward(self, x):
            return gpytorch.distributions.MultivariateNormal(self.mean_module(x), self.covar_module(x))

    likelihood = gpytorch.likelihoods.GaussianLikelihood(noise_constraint=Interval(*cfg["noise"][:2]))
    model = GP(X, y, likelihood)
    model.train(); likelihood.train()
    model.initialize(**{"covar_module.outputscale": cfg["outputscale"][2], "covar_module.base_kernel.lengthscale": cfg["lengthscale"][2],
                        "likelihood.noise": cfg["noise"][2]})
    mll = gpytorch.mlls.ExactMarginalLogLikelihood(likelihood, model)
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg["learning_rate"])
    for _ in range(cfg["training_steps"]):
        optimizer.zero_grad()
        loss = -mll(model(X), y)
        loss.backward()
        optimizer.step()
    model.eval(); likelihood.eval()
    return model


def turbo(problem, seed, design=None):
    import gpytorch
    cfg = CONFIG["turbo"]
    n_init, n_cand = design or DESIGN["turbo"], cfg["candidates"]
    rng = np.random.default_rng(seed)
    restarts, first, fallbacks = 0, True, 0
    try:
        while True:
            X, F = [], []                                     # unit-cube points and losses of this restart
            points = sobol(n_init - 1 if first else n_init, seed + 1000 * restarts)
            if first:
                u, f = problem.evaluate(problem.initial); X.append(u); F.append(f)
            for point in points:
                u, f = problem.evaluate_unit(point); X.append(u); F.append(f)
            first = False
            length, succ, fail = cfg["length"], 0, 0
            while length >= cfg["length_min"]:
                Xn, Fn = np.asarray(X), np.log10(np.asarray(F))
                mu, sigma = float(np.median(Fn)), float(Fn.std())
                sigma = 1.0 if sigma < 1e-6 else sigma
                with gpytorch.settings.max_cholesky_size(4000):
                    gp = turbo_gp(torch.from_numpy(Xn), torch.from_numpy((Fn - mu) / sigma))
                    center = Xn[int(np.argmin(Fn))]
                    weights = gp.covar_module.base_kernel.lengthscale.detach().numpy().ravel()
                    weights = weights / weights.mean()
                    weights = weights / np.prod(np.power(weights, 1.0 / D))
                    lo = np.clip(center - weights * length / 2.0, 0.0, 1.0)
                    hi = np.clip(center + weights * length / 2.0, 0.0, 1.0)
                    pert = lo + (hi - lo) * sobol(n_cand, int(rng.integers(1 << 31)))
                    mask = rng.random((n_cand, D)) <= cfg["perturbation_probability"]
                    empty = np.where(mask.sum(axis=1) == 0)[0]
                    mask[empty, rng.integers(0, D, size=len(empty))] = True
                    cand = np.tile(center, (n_cand, 1)); cand[mask] = pert[mask]
                    with torch.no_grad():
                        try:
                            sample = gp.likelihood(gp(torch.from_numpy(cand))).sample(torch.Size([1]))[0].numpy()
                        except Exception:                     # numerical failure of the joint sample: posterior mean
                            sample, fallbacks = gp(torch.from_numpy(cand)).mean.numpy(), fallbacks + 1
                best_before = min(F)
                u, f = problem.evaluate_unit(cand[int(np.argmin(sample))]); X.append(u); F.append(f)
                if f < best_before - cfg["improvement"] * abs(best_before):
                    succ, fail = succ + 1, 0
                else:
                    succ, fail = 0, fail + 1
                if succ == cfg["successes"]:
                    length, succ = min(2.0 * length, cfg["length_max"]), 0
                elif fail == cfg["failures"]:
                    length, fail = length / 2.0, 0
            restarts += 1
    except BudgetExhausted:
        pass
    return {"restarts": restarts, "sampling_fallbacks": fallbacks}


# ---------------------------------------------------------------------------------------------- GP-BO
def gpbo(problem, seed, design=None):
    from botorch.acquisition.analytic import LogExpectedImprovement
    from botorch.fit import fit_gpytorch_mll
    from botorch.models import SingleTaskGP
    from botorch.optim import optimize_acqf
    from gpytorch.mlls import ExactMarginalLogLikelihood
    cfg = CONFIG["gpbo"]
    n_init, bounds = design or DESIGN["gpbo"], torch.stack([torch.zeros(D, dtype=DT), torch.ones(D, dtype=DT)])
    X, F, state, fits, failed, retries, fallbacks = [], [], None, 0, 0, 0, 0
    try:
        u, f = problem.evaluate(problem.initial); X.append(u); F.append(f)
        for point in sobol(n_init - 1, seed):
            u, f = problem.evaluate_unit(point); X.append(u); F.append(f)
        while True:
            n = len(F)
            Xt, y = torch.from_numpy(np.asarray(X)), -torch.from_numpy(np.log10(np.asarray(F)))
            y = (y - y.mean()) / y.std()
            model = SingleTaskGP(Xt, y[:, None], outcome_transform=None)
            if state is not None:
                model.load_state_dict(state)
            if (state is None or n <= cfg["refit_every_iteration_until"] or (n <= cfg["refit_every_5_until"] and n % 5 == 0)
                    or n % cfg["refit_afterwards_every"] == 0):
                try:
                    fit_gpytorch_mll(ExactMarginalLogLikelihood(model.likelihood, model)); fits += 1
                except Exception:                             # failed fit: keep the previous hyperparameters
                    failed += 1
                    model = SingleTaskGP(Xt, y[:, None], outcome_transform=None)
                    if state is not None:
                        model.load_state_dict(state)
            state = {k: v.clone() for k, v in model.state_dict().items()}
            model.eval()
            acq, point = LogExpectedImprovement(model, best_f=y.max()), None
            for options in ({"sample_around_best": True}, {}):
                try:
                    cand, _ = optimize_acqf(acq, bounds=bounds, q=1, num_restarts=cfg["restarts"], raw_samples=cfg["raw_samples"], options=options)
                    if torch.isfinite(cand).all():
                        point = cand[0].detach().numpy(); break
                except Exception:                             # failure of the acquisition optimizer
                    retries += 1
            if point is None:                                 # last resort: the best of 1,024 Sobol points
                raw = torch.from_numpy(sobol(1024, seed + n)); fallbacks += 1
                with torch.no_grad():
                    point = raw[int(acq(raw[:, None, :]).argmax())].numpy()
            u, f = problem.evaluate_unit(point); X.append(u); F.append(f)
    except BudgetExhausted:
        pass
    return {"fits": fits, "failed_fits": failed, "acquisition_retries": retries, "acquisition_fallbacks": fallbacks}


def generator_seed(method, target, seed, replicate=0):
    return 3000000 + 100000 * replicate + 100 * seed + 10 * METHODS.index(method) + "ABC".index(target)


def run(method, target, seed, half_width=HALF_WIDTH, budget=BUDGET, design=None, replicate=0, data=None):
    """One run: evaluated weight vectors (n, 25), their losses (n,), and counters of the method."""
    torch.set_num_threads(1)                                  # the network stays float32; the models use float64 inputs
    warnings.filterwarnings("ignore")
    generator = generator_seed(method, target, seed, replicate)
    torch.manual_seed(generator); np.random.seed(generator % (1 << 31))
    problem = Problem(target, seed, half_width, budget, data)
    info = (turbo if method == "turbo" else gpbo)(problem, generator, design)
    return np.asarray(problem.states), np.asarray(problem.losses), {"generator_seed": generator, **info}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--method", choices=METHODS, required=True)
    parser.add_argument("--target", choices="ABC", required=True)
    parser.add_argument("--seed", type=int, choices=[42, 231, 232, 233, 234, 235], required=True)
    parser.add_argument("--half-width", type=float, default=HALF_WIDTH)
    parser.add_argument("--budget", type=int, default=BUDGET)
    parser.add_argument("--design", type=int, help="points of the initial design (default: 50 for turbo, 10 for gpbo)")
    parser.add_argument("--replicate", type=int, default=0, help="offsets the generator seed")
    parser.add_argument("--out")
    args = parser.parse_args()
    states, losses, info = run(args.method, args.target, args.seed, args.half_width, args.budget, args.design, args.replicate)
    print(f"{args.method}, half-width {args.half_width:g}, {args.target} seed {args.seed}: {len(losses)} evaluations, "
          f"initial loss {losses[0]:.6g}, best loss {losses.min():.6g} at evaluation {int(losses.argmin()) + 1}; {info}")
    if args.out:
        np.savez_compressed(args.out, theta=states, loss=losses)
