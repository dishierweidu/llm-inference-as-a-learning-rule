"""Ten of the eleven numerical methods of the comparison (Section 4.3, Appendix C); TuRBO-1 is in bayesopt.py.

All methods start from the same initial network as the LLM trajectories and query the same evaluator. Every
objective call is recorded and counts toward the budget, including probes that leave the incumbent unchanged
and the evaluations inside a line search. Each method has one fixed configuration.

    python baselines.py --method bobyqa --target A --seed 42 [--budget 1401] [--out FILE.npz]

Methods: adam, lbfgs (gradients of the adaptation loss), bobyqa, cma_es, nes, spsa, random_local (local
random search), cyclic_quadratic, random_quadratic, cyclic_pattern (loss values only).
"""
import argparse

import numpy as np
import torch

from network import Evaluator, fixed_data

BUDGET = 1401                                                 # evaluations, the initial network included
GRADIENT = ("adam", "lbfgs")
SEARCH = ("nes", "spsa", "cma_es", "random_local")            # the order fixes the generator seeds
COORDINATE = ("cyclic_quadratic", "random_quadratic", "cyclic_pattern")
METHODS = GRADIENT + ("bobyqa",) + SEARCH + COORDINATE

CONFIG = {
    "adam": {"lr": 0.01, "betas": (0.9, 0.999), "eps": 1e-8, "weight_decay": 0,
             "patience": 2000, "lr_factor": 0.2, "min_lr": 1e-7},
    "lbfgs": {"lr": 1.0, "history_size": 100, "max_iter": 1, "max_eval": 25, "line_search_fn": "strong_wolfe",
              "tolerance_grad": 1e-7, "tolerance_change": 1e-12, "patience": 200},
    "improvement": {"absolute": 1e-10, "relative": 1e-6},
    "bobyqa": {"initial_step": 0.1},                          # 2d + 1 = 51 interpolation points (NLopt default)
    "nes": {"lr": 0.01, "population": 12, "sigma": 0.05},
    "spsa": {"lr": 0.1, "perturbation": 0.1, "alpha": 0.602, "gamma": 0.1505},
    "cma_es": {"sigma": 0.1, "population": 13, "active_covariance": True},
    "random_local": {"sigma": 0.05},
    "coordinate": {"initial_step": 0.1, "shrink": 0.5, "grow": 1.5, "min_step": 1e-5, "max_step": 2.0},
}


class BudgetExhausted(Exception):
    pass


class Ledger:
    """Records every objective call of a run: the float32 weights, the loss, and the backward calls so far."""

    def __init__(self, budget):
        self.budget, self.states, self.losses, self.backward, self.backward_calls = budget, [], [], [], 0

    def add(self, theta, loss):
        if self.budget is not None and len(self.losses) >= self.budget:
            raise BudgetExhausted
        self.states.append(np.asarray(theta, dtype=np.float32).copy())
        self.losses.append(loss)
        self.backward.append(self.backward_calls)

    def full(self):
        return self.budget is not None and len(self.losses) >= self.budget

    def arrays(self):
        return np.asarray(self.states), np.asarray(self.losses), np.asarray(self.backward)


def gradient_method(evaluator, method, budget=BUDGET):
    """Full-batch Adam or L-BFGS on the adaptation loss.

    With budget=None the run continues until its stopping rule: Adam lowers the learning rate by the factor
    0.2 after 2,000 steps without improvement and stops at the plateau of the smallest rate; L-BFGS stops at
    the gradient tolerance or after 200 steps without improvement.
    """
    cfg, model, ledger = CONFIG[method], evaluator.model, Ledger(budget)
    if method == "adam":
        optimizer = torch.optim.Adam(model.parameters(), lr=cfg["lr"], betas=cfg["betas"], eps=cfg["eps"],
                                     weight_decay=cfg["weight_decay"])
    else:
        optimizer = torch.optim.LBFGS(model.parameters(), lr=cfg["lr"], history_size=cfg["history_size"],
                                      max_iter=cfg["max_iter"], max_eval=cfg["max_eval"],
                                      line_search_fn=cfg["line_search_fn"], tolerance_grad=cfg["tolerance_grad"],
                                      tolerance_change=cfg["tolerance_change"])
    state = {"best": float("inf"), "gradient_norm": None}

    def evaluate(backward=False):
        if ledger.full():
            raise BudgetExhausted
        value = evaluator.value()
        number = float(value.detach())
        if not torch.isfinite(value):
            raise ValueError("Non-finite objective")
        if backward:
            value.backward()
            ledger.backward_calls += 1
            state["gradient_norm"] = max(float(p.grad.abs().max()) for p in model.parameters())
        ledger.add(torch.cat([p.detach().reshape(-1) for p in model.parameters()]).numpy(), number)
        state["best"] = min(state["best"], number)
        return value

    try:
        loss = evaluate()
        anchor, last_improvement, step = state["best"], 0, 0
        while True:
            step += 1
            if method == "adam":
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                ledger.backward_calls += 1
                optimizer.step()
                loss = evaluate()
            else:
                def closure():
                    optimizer.zero_grad(set_to_none=True)
                    return evaluate(backward=True)
                optimizer.step(closure)
                loss = evaluate()
            threshold = max(CONFIG["improvement"]["absolute"], abs(anchor) * CONFIG["improvement"]["relative"])
            if anchor - state["best"] > threshold:
                anchor, last_improvement = state["best"], step
            if method == "lbfgs" and state["gradient_norm"] <= cfg["tolerance_grad"]:
                break
            if step - last_improvement >= cfg["patience"]:
                if method == "adam" and optimizer.param_groups[0]["lr"] > cfg["min_lr"]:
                    optimizer.param_groups[0]["lr"] = max(cfg["min_lr"], optimizer.param_groups[0]["lr"] * cfg["lr_factor"])
                    anchor, last_improvement = state["best"], step
                else:
                    break
    except BudgetExhausted:
        pass
    return ledger.arrays()


def search_method(evaluator, initial, method, seed, budget=BUDGET):
    """NES, SPSA, CMA-ES, and local random search. `seed` is the initialization seed of the start."""
    import cma
    cfg, ledger = CONFIG[method], Ledger(budget)
    rng = np.random.default_rng(1000000 + 100 * seed + SEARCH.index(method))
    current = np.asarray(initial, dtype=np.float32).copy()
    iteration = 0

    def evaluate(candidate):
        vector = np.asarray(candidate, dtype=np.float32)
        if ledger.full():
            raise BudgetExhausted
        if not np.isfinite(vector).all():
            raise FloatingPointError("non-finite proposed parameters")
        evaluator.install_flat(vector)
        with torch.no_grad():
            value = float(evaluator.value())
        ledger.add(vector, value)
        if not np.isfinite(value):
            raise FloatingPointError("non-finite objective")
        return value

    try:
        current_loss = evaluate(current)
        if method == "cma_es":
            strategy = cma.CMAEvolutionStrategy(current.astype(float), cfg["sigma"], {
                "popsize": cfg["population"], "seed": 1000000 + 100 * seed + SEARCH.index(method),
                "CMA_active": cfg["active_covariance"],
                "randn": lambda *shape: rng.standard_normal(shape), "verbose": -9, "verb_log": 0})
        while not ledger.full():
            iteration += 1
            if method == "random_local":
                candidate = current + cfg["sigma"] * rng.standard_normal(current.shape)
                value = evaluate(candidate)
                if value < current_loss:
                    current, current_loss = candidate.astype(np.float32), value
            elif method == "spsa":
                delta = rng.choice([-1., 1.], size=current.shape)
                c = cfg["perturbation"] / iteration ** cfg["gamma"]
                a = cfg["lr"] / iteration ** cfg["alpha"]
                plus = evaluate(current + c * delta)
                minus = evaluate(current - c * delta)
                candidate = current - a * (plus - minus) / (2 * c) * delta
                value = evaluate(candidate)                   # the updated point is evaluated as well
                if value < current_loss:
                    current, current_loss = candidate.astype(np.float32), value
            elif method == "nes":
                noise = rng.standard_normal((cfg["population"], len(current)))
                values = np.array([evaluate(current + cfg["sigma"] * z) for z in noise])
                fitness = -values
                weights = (fitness - fitness.mean()) / (fitness.std(ddof=1) + 1e-8)
                direction = (weights[:, None] * noise).mean(axis=0) / cfg["sigma"]
                candidate = current + cfg["lr"] * direction
                value = evaluate(candidate)                   # the proposed mean is compared with the current point
                if value < current_loss:
                    current, current_loss = candidate.astype(np.float32), value
            else:
                candidates = strategy.ask()
                values = [evaluate(v) for v in candidates]
                strategy.tell(candidates, values)
                index = int(np.argmin(values))
                current, current_loss = np.asarray(candidates[index], dtype=np.float32), values[index]
    except (BudgetExhausted, FloatingPointError):
        pass
    states, losses, _ = ledger.arrays()
    return states, losses


def bobyqa(objective, initial, budget=BUDGET, radius=CONFIG["bobyqa"]["initial_step"]):
    """BOBYQA (NLopt LN_BOBYQA), unbounded, the same initial step in every coordinate, no restarts.

    Returns the evaluated vectors, their losses, and how the run ended: "budget", "roundoff_limited" when
    NLopt stops on rounding error before the budget, or the NLopt result code.
    """
    import nlopt
    ledger, status = Ledger(budget), "budget"
    solver = nlopt.opt(nlopt.LN_BOBYQA, 25)
    solver.set_initial_step([radius] * 25)
    solver.set_maxeval(budget)

    def loss(candidate, gradient):
        assert gradient.size == 0 and not ledger.full()
        vector = np.array(candidate, dtype=np.float32, copy=True)
        assert np.isfinite(vector).all()
        value = objective(vector)
        ledger.add(vector, value)
        return value

    solver.set_min_objective(loss)
    try:
        solver.optimize(np.asarray(initial).astype(np.float64))
    except nlopt.RoundoffLimited:
        status = "roundoff_limited"
    states, losses, _ = ledger.arrays()
    if status == "budget" and len(losses) < budget:
        status = "nlopt_" + str(solver.last_optimize_result())
    return states, losses, status


def coordinate_method(evaluator, initial, method, target, seed, budget=BUDGET):
    """The three coordinate controllers: two probes at +-h, an optional clipped quadratic vertex, adaptive h."""
    cfg, ledger = CONFIG["coordinate"], Ledger(budget)
    theta = np.asarray(initial, dtype=np.float32).copy()

    def evaluate(candidate):
        value = evaluator(candidate)
        ledger.add(candidate, value)
        return value

    best_loss = evaluate(theta)
    step = np.full(25, cfg["initial_step"])
    rng = np.random.default_rng(20261111 + 1000 * (ord(target) - ord("A")) + seed)
    order, cursor = np.arange(25), 25
    while not ledger.full():
        if cursor == 25:
            order = rng.permutation(25) if method == "random_quadratic" else np.arange(25)
            cursor = 0
        j = int(order[cursor]); cursor += 1
        anchor, f0, h = theta.copy(), best_loss, float(step[j])
        candidates, probe_losses = [(f0, anchor)], []
        for direction in [1, -1]:
            if ledger.full():
                break
            p = anchor.copy(); p[j] = float(anchor[j]) + direction * h
            value = evaluate(p); candidates.append((value, p)); probe_losses.append(value)
        if method.endswith("quadratic") and len(probe_losses) == 2 and not ledger.full():
            fp, fm = probe_losses
            xp = float(candidates[1][1][j]) - float(anchor[j]); xm = float(candidates[2][1][j]) - float(anchor[j])
            if xp != 0 and xm != 0 and xp != xm:              # fitted at the positions written in float32
                a, b = np.linalg.solve([[xp * xp, xp], [xm * xm, xm]], [fp - f0, fm - f0])
                if a > 0 and np.isfinite(a) and np.isfinite(b):
                    delta = float(np.clip(-b / (2 * a), -2 * h, 2 * h))
                    p = anchor.copy(); p[j] = float(anchor[j]) + delta
                    candidates.append((evaluate(p), p))
        best_loss, theta = min(candidates, key=lambda item: item[0])   # earliest lowest-loss point
        gain, movement = f0 - best_loss, abs(float(theta[j]) - float(anchor[j]))
        if gain <= 0:
            step[j] = max(cfg["min_step"], h * cfg["shrink"])
        elif movement >= .9 * h:
            step[j] = min(cfg["max_step"], h * cfg["grow"])
    states, losses, _ = ledger.arrays()
    return states, losses


def run(method, target, seed, budget=BUDGET, data=None):
    """One run: evaluated weight vectors (n, 25), their losses (n,), and cumulative backward calls or None."""
    torch.set_num_threads(1)
    data = data if data is not None else fixed_data()
    evaluator, initial = Evaluator(target, data), data[f"init_{seed}"]
    evaluator.install_flat(initial)
    if method in GRADIENT:
        return gradient_method(evaluator, method, budget)
    if method in SEARCH:
        return (*search_method(evaluator, initial, method, seed, budget), None)
    if method == "bobyqa":
        return (*bobyqa(evaluator, initial, budget)[:2], None)
    if method in COORDINATE:
        return (*coordinate_method(evaluator, initial, method, target, seed, budget), None)
    raise ValueError("Unknown method: " + str(method))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--method", choices=METHODS, required=True)
    parser.add_argument("--target", choices="ABC", required=True)
    parser.add_argument("--seed", type=int, choices=[42, 231, 232, 233, 234, 235], required=True)
    parser.add_argument("--budget", type=int, default=BUDGET)
    parser.add_argument("--out")
    args = parser.parse_args()
    states, losses, backward = run(args.method, args.target, args.seed, args.budget)
    print(f"{args.method} {args.target} seed {args.seed}: {len(losses)} evaluations, initial loss {losses[0]:.6g}, "
          f"best loss {losses.min():.6g} at evaluation {int(losses.argmin()) + 1}")
    if args.out:
        arrays = {"theta": states, "loss": losses}
        if backward is not None:
            arrays["backward"] = backward
        np.savez_compressed(args.out, **arrays)
