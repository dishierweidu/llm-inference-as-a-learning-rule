"""The numerical controls of Appendix G. No LLM request is involved.

  sample size       Adam and BOBYQA on 8, 32, 128 or 512 adaptation examples (576 runs)
  start points      BOBYQA from the first LLM proposal, or from the initial network with a zeroed output layer
  radius, handoff   BOBYQA with initial step 0.01, 0.1 or 1.0; BOBYQA from the best state of a 50-update prefix
  adaptive handoff  BOBYQA from the best LLM state at fixed or plateau-chosen handoff times

The runs start from the released trajectories in `../data` where a control continues an LLM trajectory.

    python controls.py              run all four families and compare their rows with data/controls/*.csv
    python controls.py --out DIR    write the four tables to DIR
"""
import argparse
import csv
from collections import defaultdict
import itertools
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import torch

import baselines
from network import DATA, SEEDS, TARGETS, Evaluator, fixed_data

Q = baselines.BUDGET
W = Q - 1
ARMS = ("numerical", "dialogue")


def archives():
    return fixed_data(), np.load(DATA / "trajectories_llm.npz"), np.load(DATA / "trajectories_numerical.npz")


# ------------------------------------------------------------------------------------------------ sample size

def subset(target, n, draw):
    """Indices of the adaptation examples used: a sorted prefix of a fixed permutation, or all 512."""
    if n == 512:
        return np.arange(n)
    return np.sort(np.random.default_rng(96110900 + 100 * TARGETS.index(target) + draw).permutation(512)[:n])


def sample_run(job):
    target, seed, method, n, draw = job
    torch.set_num_threads(1)
    data = fixed_data()
    evaluator = Evaluator(target, data, indices=subset(target, n, draw))
    evaluator.install_flat(data[f"init_{seed}"])
    if method == "adam":
        states, losses, backward = baselines.gradient_method(evaluator, "adam", Q)
        return job, states, losses, int(backward[-1]), "budget"
    states, losses, status = baselines.bobyqa(evaluator, data[f"init_{seed}"], Q)
    return job, states, losses, 0, status


def sample_size(jobs=1):
    work = [(t, s, m, n, d) for t, s, m in itertools.product(TARGETS, SEEDS, ["bobyqa", "adam"])
            for n, d in [(512, -1)] + list(itertools.product([8, 32, 128], range(5)))]
    with Pool(jobs) as pool:
        results = pool.map(sample_run, work)
    common = min(len(losses) for _, _, losses, _, _ in results)   # evaluations reached by every run
    data = fixed_data()
    held_out = {target: Evaluator(target, data, split="test") for target in TARGETS}
    rows = []
    for (target, seed, method, n, draw), states, losses, backward, status in results:
        best, early = int(np.argmin(losses)), int(np.argmin(losses[:common]))
        rows.append(dict(task=target, method=method, seed=seed, n=n, draw=draw, calls=len(losses), backward=backward, status=status,
                         train_best=float(losses[best]), train_last=float(losses[-1]), best_at=best + 1,
                         test=held_out[target](states[best]), sample_forwards=n * len(losses),
                         distinct_weights=len({v.tobytes() for v in states}), common_evaluations=common,
                         test_at_common_evaluations=held_out[target](states[early])))
    return rows


# ----------------------------------------------------------------------------------------------- start points

def start_points(jobs=1):
    data, llm, num = archives()
    rows = []
    for target, seed in itertools.product(TARGETS, SEEDS):
        evaluator, named = Evaluator(target, data), f"{target}_seed{seed}_"
        ledger, first = llm[named + "numerical__loss"], llm[named + "numerical__theta"][1]
        initial = data[f"init_{seed}"]
        zero = initial.copy(); zero[16:] = 0                  # output weights and output bias set to zero
        shared = evaluator(initial)
        observed = {arm: llm[named + arm + "__loss"][:Q] for arm in ARMS}
        observed["bobyqa"] = num[named + "bobyqa__loss"][:Q]
        for method, theta in (("llm_first", first), ("zero_head", zero)):
            _, losses, _ = baselines.bobyqa(evaluator, theta, W)   # the initial network counts as the first evaluation
            observed[method] = np.r_[shared, losses]
        for method, loss in observed.items():
            best = np.minimum.accumulate(loss)
            for t in [1, 50, 100, 200, 350, 700, W]:
                if len(best) > t:
                    rows.append(dict(task=target, seed=seed, method=method, t=t, best=float(best[t]),
                                     relative=float(best[t] / shared), evaluations=len(loss)))
    return rows


# ------------------------------------------------------------------------------------- radius and fixed handoff

def radius_and_handoff(jobs=1):
    data, llm, num = archives()
    scales = {"radius_001": 0.01, "radius_01": 0.1, "radius_1": 1.0}
    switches = {"switch_numerical": "numerical", "switch_dialogue": "dialogue", "switch_bobyqa": "bobyqa"}
    evaluated = {}
    for target, seed, name in itertools.product(TARGETS, SEEDS, list(scales) + list(switches)):
        evaluator = Evaluator(target, data)
        start, inherited = data[f"init_{seed}"], np.empty(0)
        if name in switches:                                  # continue from the best of the first 51 evaluations
            parent = switches[name]
            key, source = f"{target}_seed{seed}_{parent}__", num if parent == "bobyqa" else llm
            inherited = source[key + "loss"][:51].copy()
            start = source[key + "theta"][np.argmin(inherited)].copy()
        _, losses, _ = baselines.bobyqa(evaluator, start, Q - len(inherited), scales.get(name, 0.1))
        evaluated[target, seed, name] = np.concatenate([inherited, losses]).astype(float)
    for target, seed, arm in itertools.product(TARGETS, SEEDS, ARMS):
        evaluated[target, seed, arm] = llm[f"{target}_seed{seed}_{arm}__loss"][:Q].astype(float)
    return [dict(task=t, seed=s, name=n, q=len(y), best50=float(y[:51].min()), best_end=float(y.min()), last=float(y[-1]),
                 new_objectives=0 if n in ARMS else len(y) - (51 if n in switches else 0)) for (t, s, n), y in sorted(evaluated.items())]


# -------------------------------------------------------------------------------------------- adaptive handoff

def plateau(loss):
    """Evaluation at which the handoff takes place: 15 updates without a new best loss, at most 200 updates."""
    best, last = loss[0], 0
    for t, value in enumerate(loss[1:201], 1):
        if value < best:
            best, last = value, t
        if t - last == 15:
            return t + 1
    return 201


def restarted(job):
    target, theta, budget = job
    torch.set_num_threads(1)
    return baselines.bobyqa(Evaluator(target), theta, budget)[1]


def adaptive_handoff(jobs=1):
    data, llm, num = archives()
    tokens = defaultdict(list)
    with open(DATA / "reply_records.csv") as stream:
        for row in csv.DictReader(stream):
            tokens[row["run"]].append(int(row["prompt_tokens"]) + int(row["completion_tokens"]))
    plan, work = [], {}
    for target, seed in itertools.product(TARGETS, SEEDS):
        bkey = f"{target}_seed{seed}_bobyqa__"
        bt, bl = num[bkey + "theta"], num[bkey + "loss"]
        for arm in ARMS:
            key = f"{target}_seed{seed}_{arm}"
            theta, loss, replies = (llm[key + "__" + k] for k in ("theta", "loss", "reply"))
            cost = np.r_[0, np.cumsum(tokens[key])]
            for label, q in [(f"fixed_Q{v}", v) for v in (25, 50, 100, 200)] + [("appendix_T50", 51), ("adaptive_K15", plateau(loss))]:
                for name, states, values in ((arm, theta, loss), ("bobyqa", bt, bl)):
                    work.setdefault((target, seed, name, q), (target, states[int(np.argmin(values[:q]))].copy(), Q - q))
                plan.append((target, seed, arm, label, q, loss, bl, cost, replies))
    with Pool(jobs) as pool:
        suffixes = dict(zip(work, pool.map(restarted, list(work.values()))))
    rows = []
    for target, seed, arm, label, q, loss, bl, cost, replies in plan:
        values, control = suffixes[target, seed, arm, q], suffixes[target, seed, "bobyqa", q]
        for budget in (701, Q):
            suffix = values[:budget - q]
            rows.append(dict(task=target, seed=seed, parent=arm, policy=label, budget=budget, prefix_Q=q, consumed=q + len(suffix),
                             hybrid=min(float(min(loss[:q])), float(min(suffix))), llm=float(min(loss[:budget])), bobyqa=float(min(bl[:budget])),
                             restarted_bobyqa=min(float(min(bl[:q])), float(min(control[:budget - q]))),
                             prefix_tokens=int(cost[replies[q - 1]]), full_tokens=int(cost[replies[budget - 1]])))
    return rows


FAMILIES = {"sample_size_runs.csv": sample_size, "start_point_controls.csv": start_points,
            "radius_handoff_runs.csv": radius_and_handoff, "adaptive_handoff_runs.csv": adaptive_handoff}


def compare_with_archive(jobs=1):
    """For each table: rows equal to the archived table, archived rows, regenerated rows."""
    result = {}
    for name, family in FAMILIES.items():
        rows = [{key: str(value) for key, value in row.items()} for row in family(jobs)]
        archived = list(csv.DictReader(open(DATA / "controls" / name)))
        result[name] = (sum(a == b for a, b in zip(archived, rows)), len(archived), len(rows))
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--jobs", type=int, default=4)
    args = parser.parse_args()
    torch.set_num_threads(1)
    if args.out:
        args.out.mkdir(parents=True, exist_ok=True)
        for name, family in FAMILIES.items():
            rows = family(args.jobs)
            with open(args.out / name, "w", newline="") as stream:
                writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
                writer.writeheader()
                writer.writerows(rows)
            print(name, len(rows), "rows")
    else:
        for name, (same, archived, mine) in compare_with_archive(args.jobs).items():
            print(f"{name}: {same} of {archived} archived rows regenerated exactly ({mine} rows computed)")
