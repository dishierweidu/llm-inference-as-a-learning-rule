# Code of the experiments

This folder holds the implementation behind the experiments of the manuscript: how a request to the controller
is built, how a reply is validated and executed, the adaptation loop, the eleven numerical methods of the
comparison, and the numerical controls. `check_code.py` verifies the code against the archived records in
`../data`.

For the [pinned dependencies](requirements.txt), use Python 3.13. To inspect the recorded runs with just
NumPy, see the [quick start](../README.md#quick-start) or [中文快速上手](../README.zh-CN.md#快速上手).

## Files

| File | Content | Manuscript |
|---|---|---|
| `network.py` | The 25-parameter network, the flattened order of its weights, and the evaluator: load a complete weight vector, return the float32 mean squared error on the 512 adaptation examples | Section 3, Appendix B |
| `targets.py` | Targets A, B and C, their three example sets, and the six initial networks, from their seeds | Appendix A |
| `interface.py` | Every request of the study: system messages, architecture field, structural description, ledger, recent exchanges, the reduced interfaces, the reasoning-off request, the mirrored-feedback pair, the request of the second controller; and the validation of a reply | Section 3, Appendix B, Sections 5.1, 7.1 to 7.3 |
| `loop.py` | The adaptation loop for both history conditions, with a client for an OpenAI-compatible endpoint | Section 3 |
| `intervention.py` | Selection of the 200 states of the feedback intervention and construction of its 400 requests | Section 5.1 |
| `baselines.py` | Adam, L-BFGS, BOBYQA, CMA-ES, NES, SPSA, local random search, and the three coordinate controllers, each with its one fixed configuration | Section 4.3, Appendix C |
| `bayesopt.py` | TuRBO-1 with the reference hyperparameters, and Gaussian-process Bayesian optimization with the BoTorch defaults and log expected improvement, on a box around the initial network | Section 4.3, Appendices C and G.3 |
| `controls.py` | Sample-size, start-point, radius and handoff controls | Appendix G |
| `check_code.py` | Runs the checks below and writes `check_report.txt` in the working directory | |

## The loop

`loop.run` repeats five steps until the requested number of valid updates is reached.

1. Build the request from the ledger: the current weights with their measured loss, every earlier evaluated
   point, the architecture, and the structural description of the current weights (`interface.ledger_request`).
   In Ledger+5 the last five exchanges are added (`interface.with_recent_exchanges`): each earlier request with
   its ledger replaced by a prefix reference, the final message of its reply, and the outcome.
2. Send the request and receive a reply.
3. Validate the final message of the reply (`interface.submitted_weights`): one JSON object `new_parameters`
   with all four tensors in their declared shapes and finite numbers. The reasoning text is never parsed.
4. A valid submission is cast to float32, loaded, and evaluated once. It becomes the current point whether its
   loss is lower, equal, or higher; the previous point moves to the ledger.
5. An invalid reply leaves the state unchanged and uses no evaluation. The next request carries the next
   reply number and seed.

The functions that build requests take the parameter schema, ledger points, and the reply number as arguments.
The examples enter only `network.Evaluator`.

| Condition | Request |
|---|---|
| Ledger | `ledger_request` |
| Ledger+5 | `with_recent_exchanges(ledger_request(...), last five exchanges)` |
| Reasoning off (Section 7.1) | `reasoning_off` applied to the request |
| No structural description, minimal prompt, both removed (Section 7.2) | `reduced_interface` |
| Feedback intervention (Section 5.1) | `intervention.request_pair`, built on `mirrored_feedback` |
| Second controller (Section 7.3) | `for_second_controller` applied last |

For the second controller, `for_second_controller` keeps messages, temperature and seed, expresses the
reasoning switch in the fields of that model's interface, and sets an output limit of 131,072 tokens. Its
`history_first` option lists the fields of the user message with the ledger before the current point; the first
request of every trajectory uses the original order, so that both controllers receive the same first request.

## Running

Run the examples below from the `code/` directory after installing `requirements.txt`. Only the first
command contacts a model endpoint. Replace the example URL and model name before running it.

```bash
python loop.py --url https://HOST/v1/chat/completions --model MODEL --target A --seed 231 --history ledger --updates 20 --out run_A231
python baselines.py --method bobyqa --target A --seed 42
python bayesopt.py --method turbo --target A --seed 42
python controls.py --out controls_out
python targets.py
python check_code.py
```

`loop.py` reads the key of the endpoint from the environment variable `CONTROLLER_API_KEY` and writes every
request, every response, and one line per reply. A reply is accepted only when the response names the
requested model. Replies are sampled by the model, so a new run produces a new trajectory; the archived
trajectories are the record of the study. The numerical methods and controls are deterministic; the stochastic
ones draw from generators whose seeds are fixed by the method and the start.

## What `check_code.py` verifies

The script sends no request. It compares the code with the released records, bit for bit for numbers and
character for character for requests.

1. **Targets.** The regenerated examples, normalization constants and initial networks equal
   `data/fixed_data.npz` and `data/targets.json`.
2. **Evaluator.** The recomputed loss of every archived LLM state equals the archived loss: main study,
   reasoning off, reduced interfaces, and the replication.
3. **Requests.** The 108 archived requests in `data/reasoning_samples/records/` are rebuilt from the released
   weights, losses and reply records. The 54 Ledger requests are rebuilt from numbers alone. For the 54
   Ledger+5 requests, the final messages of the five preceding replies are text of the model and are read from
   the archived request; their requests, outcomes and points are rebuilt. The three archived first requests of
   the reduced interfaces are rebuilt as well.
4. **Loop.** The loop is driven with the archived submissions of all 36 main trajectories, with an invalid reply
   at every recorded position. Its losses, weight vectors, reply numbers and validity decisions equal the
   archive. The default covers the first 100 updates of every trajectory. Use `--full` for all 1,400.
5. **Intervention.** The selection rule reproduces the 200 archived states, and a request pair differs in the
   shown current loss and in nothing else.
6. **Baselines.** The 180 runs of the ten methods of `baselines.py` are run again and equal
   `data/trajectories_numerical.npz` over the 1,401 evaluations, including the cumulative backward calls of Adam
   and L-BFGS. Adam run to its stopping rule on A, seed 42, reproduces the best loss behind the attained upper
   bound of Appendix A.
7. **Controls.** The four tables in `data/controls/` are regenerated row by row.
8. **Bayesian optimization.** The 18 TuRBO-1 runs of Section 4.3 are run again and equal
   `data/trajectories_numerical.npz`. The default covers their first 100 evaluations; `--full` covers all 1,401
   and, for the 180 further runs of Appendix G.3 in `data/bayesopt/`, the first 100 evaluations of each.
   A run on a prefix of the budget equals the prefix of the full run.

The release checks used the versions in `requirements.txt`. On another platform or version, floating-point
results can differ in the last digit. The script then reports how many items agree exactly. In Bayesian
optimization a last-digit difference can change which candidate is selected. If the run then follows
another path, the script reports the largest deviation of the best-loss curve.

## Check against the complete record

The request and reply files of the study are larger than this archive can hold. Before release, the code of
this folder was checked against all of them. The loop was driven with the recorded response to every request
of the 360 LLM trajectories inside their analysis windows: 36 of the main study, 36 with reasoning off, 108
with reduced interfaces, and 180 of the replication. For all 153,027 reply records it rebuilt the messages,
sampling settings and seed of the request character for character, and it reproduced every validity decision,
every loss, and all 147,600 executed weight vectors. For the replication this includes the field order of each
request, which is recorded in the column `history_first` of `data/replication/reply_records.csv`. The 800
requests of the feedback intervention, 400 to each controller, were rebuilt character for character from the
released trajectories.

## Outside this folder

- The code that queued requests and stored files during the experiments. It has no part in the content of a
  request or in the handling of a reply.
- The offline analyses of the recorded trajectories (same-state alternatives, coordinate geometry, integrated
  errors, statistics). The public repository includes [derived figure data](../figure_data/) and
  [plotting scripts](../plotting/), which depend on analysis files outside this release.
- The review of the sampled reasoning records, which was done by reading them.
