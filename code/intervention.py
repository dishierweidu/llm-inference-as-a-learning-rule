"""The feedback intervention of Section 5.1: selection of the 200 states and construction of the 400 requests.

A state is eligible when the preceding update changed exactly one weight, the weight vector had not been
evaluated before, the loss changed by a nonzero amount of at most 1% of the preceding loss, and the mirrored
loss is not negative. From the eligible states of the 18 Ledger trajectories, 100 are drawn after a rise and
100 after a fall, in rotation over the trajectories. The selection reads the first 1,201 evaluated points of
every trajectory, so the states lie among updates 1 to 1,199.

    python intervention.py        regenerate the selection and compare it with data/feedback_intervention.csv
"""
import csv
import random

import numpy as np

import interface
from network import DATA, SEEDS, TARGETS, unflatten

SELECTION_SEED = 20261119
POINTS = 1201


def ledger_runs():
    return sorted(f"{target}_seed{seed}_numerical" for target in TARGETS for seed in SEEDS)


def select_states(trajectories, points=POINTS, selection_seed=SELECTION_SEED):
    """The 200 states, in the order of their identifiers 000 to 199."""
    rng = random.Random(selection_seed)
    runs = ledger_runs()
    groups = {"rise": {}, "fall": {}}
    for run in runs:
        theta, loss = trajectories[run + "__theta"][:points], trajectories[run + "__loss"][:points]
        seen = {theta[0].tobytes()}
        for i in range(1, len(loss) - 1):
            new = theta[i].tobytes() not in seen
            seen.add(theta[i].tobytes())
            delta = float(loss[i] - loss[i - 1])
            mirrored = interface.mirrored_loss(float(loss[i - 1]), float(loss[i]))
            if (not new or np.count_nonzero(theta[i] != theta[i - 1]) != 1 or delta == 0
                    or abs(delta) > .01 * loss[i - 1] or mirrored < 0 or (mirrored - loss[i - 1]) * delta >= 0):
                continue
            groups["rise" if delta > 0 else "fall"].setdefault(run, []).append((i, mirrored))
    states = []
    for change, group in groups.items():
        order = list(runs)
        rng.shuffle(order)
        for eligible in group.values():
            rng.shuffle(eligible)
        for j in range(100):
            run = order[j % len(order)]
            i, mirrored = group[run].pop()
            loss = trajectories[run + "__loss"]
            states.append({"run": run, "valid_update": i, "recorded_change": change,
                           "previous_loss": float(loss[i - 1]), "recorded_loss": float(loss[i]), "flipped_loss": mirrored})
    rng.shuffle(states)
    for index, state in enumerate(states):
        state["state"] = f"{index:03d}"
        state["first_sent"] = rng.sample(["recorded", "mirrored"], 2)[0]
    return states


def request_pair(state, trajectories, reply_numbers, model):
    """The two requests of one state: the recorded Ledger request and the one with the mirrored loss."""
    run, i = state["run"], state["valid_update"]
    seed = int(run.split("_")[1][4:])
    theta, loss = trajectories[run + "__theta"], trajectories[run + "__loss"]
    points = [interface.point({k: v.tolist() for k, v in unflatten(theta[q]).items()}, float(loss[q])) for q in range(i + 1)]
    decision = int(reply_numbers[run][i])                     # the request that follows the reply producing state i
    request = interface.ledger_request(model, seed, decision, points[i], points[:i])
    return interface.mirrored_feedback(request, state["previous_loss"], state["recorded_loss"], state["flipped_loss"])


def compare_with_archive():
    trajectories = np.load(DATA / "trajectories_llm.npz")
    states = select_states(trajectories)
    archived = list(csv.DictReader(open(DATA / "feedback_intervention.csv")))
    same = sum(a["state"] == s["state"] and a["run"] == s["run"] and int(a["valid_update"]) == s["valid_update"]
               and a["recorded_change"] == s["recorded_change"] and float(a["previous_loss"]) == s["previous_loss"]
               and float(a["recorded_loss"]) == s["recorded_loss"] and float(a["flipped_loss"]) == s["flipped_loss"]
               for a, s in zip(archived, states))
    return same, len(archived), len(states)


if __name__ == "__main__":
    same, archived, selected = compare_with_archive()
    print(f"{same} of {archived} archived states are reproduced by the selection rule ({selected} selected)")
