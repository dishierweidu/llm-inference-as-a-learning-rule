"""Check the code of this folder against the archived records in `../data`.

    python check_code.py [--full] [--jobs N]

  1  targets        regenerated examples and initial networks        = data/fixed_data.npz, data/targets.json
  2  evaluator      recomputed loss of every archived LLM state      = the archived loss
  3  requests       requests rebuilt from the numerical records      = the 108 archived requests and the three
                                                                       archived first requests of the reduced interfaces
  4  loop           the loop driven by the archived submissions      = the archived trajectories
  5  intervention   states selected by the stated rule               = data/feedback_intervention.csv
  6  baselines      the ten numerical methods run again              = data/trajectories_numerical.npz
  7  controls       the numerical controls of Appendix G run again   = data/controls/*.csv
  8  bayesopt       TuRBO-1 run again                                = data/trajectories_numerical.npz
                    the other Bayesian-optimization runs, in part    = data/bayesopt/trajectories.npz

Equality means bit for bit for numbers and character for character for requests. Step 4 replays the first 100
updates of each of the 36 main trajectories; --full replays all 1,400 updates and rebuilds every request on
the way (about two minutes per trajectory). Step 8 runs the first 100 evaluations of the 18 TuRBO-1 runs of
Section 4.3; --full runs all 1,401 of them (several minutes per run) and the first 100 evaluations of the 180
further runs of Appendix G. No request is sent anywhere. The output of a run is written to check_report.txt.
With four processes the default run takes a few minutes.
"""
import argparse
import csv
from collections import defaultdict
import json
from multiprocessing import Pool
import sys

import numpy as np
import torch

import baselines
import bayesopt
import controls
import interface
import intervention
import loop
import targets
from network import DATA, SCHEMA, SEEDS, TARGETS, Evaluator, fixed_data, unflatten

MODEL = "deepseek-ai/DeepSeek-V4.1-Flash-1017"
LINES = []


def say(text):
    print(text, flush=True)
    LINES.append(text)


def seed_of(run):
    return int(run.split("_")[1][4:])


def as_point(theta, loss):
    return interface.point({name: tensor.tolist() for name, tensor in unflatten(theta).items()}, float(loss))


def replies_by_run(path):
    rows = defaultdict(list)
    for row in csv.DictReader(open(path)):
        rows[(row.get("condition", ""), row["run"])].append(row)
    return rows


# ------------------------------------------------------------------------------------------------- 1 targets

def check_targets():
    exact, total, worst, constants = targets.compare(*targets.generate())
    say(f"1 targets       {exact} of {total} regenerated arrays equal the archive bit for bit"
        + (f" (largest deviation of the others {worst:.3g})" if exact < total else "")
        + f"; coefficients equal: {constants}")
    return exact == total and constants


# ----------------------------------------------------------------------------------------------- 2 evaluator

def archived_llm_sets():
    sets = [("main study", np.load(DATA / "trajectories_llm.npz"), None),
            ("reasoning off", np.load(DATA / "no_thinking" / "trajectories.npz"), None)]
    for name in ("ablations", "replication"):
        z = np.load(DATA / name / "trajectories.npz")
        for prefix in sorted({key.split("__")[0] for key in z.files}):
            sets.append((f"{name}: {prefix}", z, prefix))
    return sets


def check_evaluator(data):
    ok = True
    evaluators = {target: Evaluator(target, data) for target in TARGETS}
    for label, z, prefix in archived_llm_sets():
        runs = sorted({key.rsplit("__", 1)[0] for key in z.files if key.endswith("__theta") and (prefix is None or key.startswith(prefix + "__"))})
        same = total = 0
        for run in runs:
            target = run.split("__")[-1][0]
            theta, loss = z[run + "__theta"], z[run + "__loss"]
            total += len(loss)
            same += sum(evaluators[target](vector) == float(value) for vector, value in zip(theta, loss))
        say(f"2 evaluator     {label}: {same} of {total} archived losses recomputed bit for bit ({len(runs)} trajectories)")
        ok &= same == total
    return ok


# ------------------------------------------------------------------------------------------------ 3 requests

POINTS = {}


def rebuild_request(sample, trajectories, replies, archived):
    """The request of an archived sample, rebuilt from the released weights, losses and reply records."""
    run, reply = sample["run"], int(sample["reply"])
    theta, loss = trajectories[run + "__theta"], trajectories[run + "__loss"]
    valid = [int(row["valid"]) for row in replies[("", run)]]
    if run not in POINTS:
        POINTS[run] = [as_point(vector, value) for vector, value in zip(theta, loss)]
    points = POINTS[run]

    def base(decision):
        k = sum(valid[:decision])                             # index of the current point of this request
        return interface.ledger_request(MODEL, seed_of(run), decision, points[k], points[:k]), k

    request, _ = base(reply - 1)
    if not run.endswith("_dialogue"):
        return request
    # Ledger+5: the final outputs of the five preceding replies are text of the model and are read from the
    # archived request; their requests, outcomes and resulting points are rebuilt from the numerical records.
    recorded = json.loads(archived["messages"][1]["content"])["recent_dialogue"]["exchanges"]
    exchanges = []
    for item in recorded:
        decision = item["decision_index"]
        earlier, k = base(decision)
        executed = bool(valid[decision])
        response = {"choices": [{"finish_reason": item["messages"][2]["content"]["finish_reason"], "message": item["messages"][1]}]}
        exchanges.append(interface.exchange(earlier, response, executed, points[k + executed]))
    assert [item["decision_index"] for item in exchanges] == list(range(max(0, reply - 1 - interface.RECENT_EXCHANGES), reply - 1))
    return interface.with_recent_exchanges(request, exchanges)


def check_requests(data):
    trajectories = np.load(DATA / "trajectories_llm.npz")
    replies = replies_by_run(DATA / "reply_records.csv")
    counts = {"ledger": [0, 0], "ledger+5": [0, 0]}
    for sample in csv.DictReader(open(DATA / "reasoning_samples" / "sample_manifest.csv")):
        path = DATA / "reasoning_samples" / "records" / f"{sample['sample_id']}_request.json"
        if not path.exists():
            continue
        archived = json.loads(path.read_text())
        rebuilt = rebuild_request(sample, trajectories, replies, archived)
        kind = "ledger+5" if sample["run"].endswith("_dialogue") else "ledger"
        counts[kind][1] += 1
        counts[kind][0] += json.dumps(rebuilt) == json.dumps(archived)
    say(f"3 requests      Ledger: {counts['ledger'][0]} of {counts['ledger'][1]} archived requests rebuilt character for character")
    say(f"3 requests      Ledger+5: {counts['ledger+5'][0]} of {counts['ledger+5'][1]} archived requests rebuilt character for character")
    evaluator = Evaluator("C", data)
    evaluator.install_flat(data["init_42"])
    first = interface.ledger_request(MODEL, 42, 0, interface.point(evaluator.parameters(), evaluator.loss()), [])
    variants = 0
    for variant in interface.VARIANTS[1:]:
        archived = json.loads((DATA / "ablations" / "requests" / f"{variant}_first_request.json").read_text())
        variants += json.dumps(interface.reduced_interface(first, variant)) == json.dumps(archived)
    say(f"3 requests      reduced interfaces: {variants} of 3 archived first requests rebuilt character for character")
    return counts["ledger"][0] == counts["ledger"][1] and counts["ledger+5"][0] == counts["ledger+5"][1] and variants == 3


# ---------------------------------------------------------------------------------------------------- 4 loop

INVALID_REPLIES = {                                           # stand-ins with the recorded kind of failure
    "length": {"finish_reason": "length", "content": ""},
    "json": {"finish_reason": "stop", "content": '{"new_parameters": '},
    "shape": {"finish_reason": "stop", "content": json.dumps({"new_parameters": {name: [] for name in SCHEMA}})},
    "type": {"finish_reason": "stop", "content": json.dumps({"new_parameters": {name: "0" for name in SCHEMA}})},
}


def replay(job):
    """Drive the loop with the archived submissions of one trajectory and compare what it records."""
    run, updates = job
    torch.set_num_threads(1)
    target, _, arm = run.split("_")
    z = np.load(DATA / "trajectories_llm.npz")
    theta, loss, reply_of = z[run + "__theta"], z[run + "__loss"], z[run + "__reply"]
    rows = [row for row in csv.DictReader(open(DATA / "reply_records.csv")) if row["run"] == run]
    produced = {int(reply): index for index, reply in enumerate(reply_of) if index}

    def send(request):
        reply = json.loads(request["messages"][1]["content"])["decision_index"] + 1
        assert request["seed"] == 100000 * seed_of(run) + reply - 1
        row = rows[reply - 1]
        if int(row["valid"]):
            parameters = {name: tensor.tolist() for name, tensor in unflatten(theta[produced[reply]]).items()}
            message, finish = interface.compact({"new_parameters": parameters}), "stop"
        else:
            stand_in = INVALID_REPLIES.get(row["invalid_kind"], INVALID_REPLIES["json"])
            message, finish = stand_in["content"], stand_in["finish_reason"]
        return {"model": MODEL, "choices": [{"finish_reason": finish, "message": {"role": "assistant", "content": message}}]}

    record = loop.run(send, MODEL, target, seed_of(run), history="ledger+5" if arm == "dialogue" else "ledger", updates=updates)
    states = [entry for entry in record if entry["valid"]]
    same_loss = sum(entry["loss_after"] == float(loss[q]) for q, entry in enumerate(states, start=1))
    same_theta = sum(np.array_equal(np.concatenate([np.ravel(entry["parameters"][n]) for n in SCHEMA]).astype(np.float32), theta[q])
                     for q, entry in enumerate(states, start=1))
    same_reply = sum(entry["reply"] == int(reply_of[q]) for q, entry in enumerate(states, start=1))
    same_validity = sum(entry["valid"] == bool(int(rows[entry["reply"] - 1]["valid"])) for entry in record)
    return len(states), same_loss, same_theta, same_reply, len(record), same_validity


def check_loop(full, jobs):
    updates = 1400 if full else 100
    runs = [f"{target}_seed{seed}_{arm}" for target in TARGETS for seed in SEEDS for arm in ("numerical", "dialogue")]
    with Pool(jobs) as pool:
        results = pool.map(replay, [(run, updates) for run in runs])
    states, loss, theta, reply, replies, validity = (sum(column) for column in zip(*results))
    say(f"4 loop          {len(runs)} trajectories, first {updates} updates: {loss} of {states} losses, {theta} of {states} weight vectors, "
        f"{reply} of {states} reply numbers and the validity of {validity} of {replies} replies equal the archive")
    return loss == theta == reply == states and validity == replies


# -------------------------------------------------------------------------------------------- 5 intervention

def check_intervention():
    same, archived, selected = intervention.compare_with_archive()
    say(f"5 intervention  {same} of {archived} archived states reproduced by the selection rule")
    trajectories = np.load(DATA / "trajectories_llm.npz")
    reply_numbers = {run: trajectories[run + "__reply"] for run in intervention.ledger_runs()}
    states, pairs = intervention.select_states(trajectories)[:20], 0
    for state in states:
        pair = intervention.request_pair(state, trajectories, reply_numbers, MODEL)
        a, b = (json.loads(pair[side]["messages"][1]["content"]) for side in ("recorded", "mirrored"))
        shown = b["current_point"].pop("loss"), a["current_point"].pop("loss")
        pairs += (a == b and shown == (state["flipped_loss"], state["recorded_loss"])
                  and all(pair["recorded"][k] == pair["mirrored"][k] for k in pair["recorded"] if k != "messages")
                  and pair["recorded"]["messages"][0] == pair["mirrored"]["messages"][0])
    say(f"5 intervention  {pairs} of {len(states)} request pairs differ in the shown current loss and in nothing else")
    return same == archived and pairs == len(states)


# ----------------------------------------------------------------------------------------------- 6 baselines

def rerun(job):
    method, target, seed = job
    states, losses, backward = baselines.run(method, target, seed)
    z = np.load(DATA / "trajectories_numerical.npz")
    key = f"{target}_seed{seed}_{method}"
    exact = (np.array_equal(states, z[key + "__theta"]) and np.array_equal(losses, z[key + "__loss"])
             and (backward is None or np.array_equal(backward, z[key + "__backward"])))
    n = min(len(losses), len(z[key + "__loss"]))
    deviation = float(np.abs(np.minimum.accumulate(losses[:n]) - np.minimum.accumulate(z[key + "__loss"][:n])).max())
    return method, exact, deviation


def long_adam():
    """The uncapped Adam run on A, seed 42, whose best loss is the attained upper bound of Appendix A."""
    data = fixed_data()
    evaluator = Evaluator("A", data)
    evaluator.install_flat(data["init_42"])
    _, losses, _ = baselines.gradient_method(evaluator, "adam", budget=None)
    return float(losses.min()), int(losses.argmin()) + 1, len(losses)


def check_baselines(jobs):
    work = [(method, target, seed) for method in baselines.METHODS for target in TARGETS for seed in SEEDS]
    with Pool(jobs) as pool:
        results = pool.map(rerun, work)
    ok = True
    for method in baselines.METHODS:
        mine = [r for r in results if r[0] == method]
        exact = sum(r[1] for r in mine)
        say(f"6 baselines     {method}: {exact} of {len(mine)} runs equal the archive bit for bit over 1,401 evaluations"
            + (f" (largest deviation of the best-loss curve {max(r[2] for r in mine):.3g})" if exact < len(mine) else ""))
        ok &= exact == len(mine)
    z = np.load(DATA / "trajectories_numerical.npz")
    best, evaluation, total = long_adam()
    same = best == float(z["A_seed42_adam_long_best__loss"]) and evaluation == int(z["A_seed42_adam_long_best__evaluation"])
    say(f"6 baselines     Adam to its stopping rule on A, seed 42: {total} evaluations, best loss {best:.9g} at evaluation "
        f"{evaluation}; equal to the archived values: {same}")
    return ok and same


# ------------------------------------------------------------------------------------------------ 7 controls

def check_controls(jobs):
    ok = True
    for name, (same, archived, mine) in controls.compare_with_archive(jobs).items():
        say(f"7 controls      {name}: {same} of {archived} archived rows regenerated exactly")
        ok &= same == archived == mine
    return ok


# ------------------------------------------------------------------------------------------------ 8 bayesopt

PREFIX = 100                                                  # evaluations of a run that is checked in part
MAIN = "turbo_h3"                                             # TuRBO-1 of Section 4.3, stored as method "turbo"


def rerun_bayesopt(job):
    configuration, method, target, seed, half_width, design, replicate, evaluations = job
    states, losses, _ = bayesopt.run(method, target, seed, half_width, budget=evaluations, design=design, replicate=replicate)
    if configuration == MAIN:
        z, key = np.load(DATA / "trajectories_numerical.npz"), f"{target}_seed{seed}_turbo"
    else:
        z, key = np.load(DATA / "bayesopt" / "trajectories.npz"), f"{configuration}__{target}_seed{seed}"
    theta, loss = z[key + "__theta"][:evaluations], z[key + "__loss"][:evaluations]
    exact = np.array_equal(states, theta) and np.array_equal(losses, loss)
    n = min(len(losses), len(loss))
    deviation = float(np.abs(np.minimum.accumulate(losses[:n]) - np.minimum.accumulate(loss[:n])).max())
    return configuration, exact, deviation


def check_bayesopt(full, jobs):
    rows = list(csv.DictReader(open(DATA / "bayesopt" / "runs.csv")))
    work, length = [], {}
    for row in rows:
        name = row["configuration"]
        if name != MAIN and not full:
            continue
        length[name] = int(row["evaluations"]) if name == MAIN and full else PREFIX
        work.append((name, row["method"], row["task"], int(row["seed"]), float(row["half_width"]), int(row["design_points"]),
                     int(row["replicate"]), length[name]))
    work.sort(key=lambda job: -job[-1])                       # the long runs first
    with Pool(jobs) as pool:
        results = pool.map(rerun_bayesopt, work, chunksize=1)
    ok = True
    for name in length:
        mine = [r for r in results if r[0] == name]
        exact = sum(r[1] for r in mine)
        span = f"over {length[name]:,} evaluations" if name == MAIN and full else f"over their first {length[name]} evaluations"
        say(f"8 bayesopt      {'TuRBO-1 of Section 4.3' if name == MAIN else name}: {exact} of {len(mine)} runs equal the archive bit for bit {span}"
            + (f" (largest deviation of the best-loss curve {max(r[2] for r in mine):.3g})" if exact < len(mine) else ""))
        ok &= exact == len(mine)
    return ok


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--full", action="store_true", help="replay all 1,400 updates of every trajectory in step 4 and run step 8 in full")
    parser.add_argument("--jobs", type=int, default=4)
    args = parser.parse_args()
    torch.set_num_threads(1)
    data = fixed_data()
    import cma, jsonschema, nlopt
    from importlib.metadata import version
    say(f"Python {sys.version.split()[0]}, torch {torch.__version__}, numpy {np.__version__}, jsonschema {version('jsonschema')}, "
        f"nlopt {nlopt.__version__}, cma {cma.__version__}, scipy {version('scipy')}, gpytorch {version('gpytorch')}, "
        f"linear_operator {version('linear_operator')}, botorch {version('botorch')}")
    results = [check_targets(), check_evaluator(data), check_requests(data), check_loop(args.full, args.jobs),
               check_intervention(), check_baselines(args.jobs), check_controls(args.jobs),
               check_bayesopt(args.full, args.jobs)]
    say(f"{sum(results)} of {len(results)} checks agree with the archive")
    with open("check_report.txt", "w") as stream:
        stream.write("\n".join(LINES) + "\n")
    sys.exit(0 if all(results) else 1)
