# LLM Inference as a Learning Rule: Neural Weight Adaptation from Scalar Feedback

Data and code of the experiments in the paper of the same title.

In the study, a large language model sits where an optimizer such as Adam normally sits in a training loop.
At every step it reads the weight vectors evaluated so far with their scalar losses and writes the complete next
weight vector of a 25-parameter ReLU network. Every valid proposal is executed, whether the loss falls or rises.
The model sees no examples, labels or gradients.

This repository holds the recorded trajectories, the reply and reasoning records, and the implementation of the
loop and of the numerical methods it is compared with:

- 36 LLM trajectories of 1,400 executed updates each (three function-fitting targets A, B and C, six
  initializations, two history conditions), with DeepSeek-V4.1-Flash as the controller;
- the same trajectories with reasoning disabled (500 updates) and with three reduced interfaces (200 updates);
- a matched replication of the first 500 updates and of all interventions with a second controller, Qwen3.8-27B;
- 198 runs of eleven numerical optimizers from the same initializations and with the same evaluation budget;
- the feedback intervention, the control experiments, and 216 sampled reasoning records.

## Layout

| Path | Content |
|---|---|
| `data/` | The recorded trajectories and records, listed file by file [below](#data-files) |
| `code/` | The implementation of the experiments: request construction and reply validation (`interface.py`), the adaptation loop (`loop.py`), targets and evaluator, the feedback intervention, the eleven numerical methods (`baselines.py`, `bayesopt.py`), the numerical controls (`controls.py`), and `check_code.py`, which verifies all of it against `data/`. See [`code/README.md`](code/README.md) |
| `figure_data/` | Derived tables behind the figures of the paper: per-block statistics, best loss at block ends, the streaks, the streak drawn in Figure 4, the aligned recoveries of Figure 5, and the values drawn in Figure 1 |
| `plotting/` | The Matplotlib scripts that drew the data figures of the paper, kept for reference (see [Scope](#scope)) |
| `LICENSE` | CC BY-NC 4.0 |

## Getting started

The data files need only Python 3.9 or later and NumPy.

```python
import numpy as np

runs = np.load("data/trajectories_llm.npz")
theta = runs["A_seed231_numerical__theta"]   # (1401, 25) float32: the initial network and 1,400 updates
loss = runs["A_seed231_numerical__loss"]     # (1401,) adaptation loss of every evaluated network
print(loss[0], loss.min())
```

The code needs Python 3.10 or later and the packages in `code/requirements.txt`. `check_code.py` sends no
request to any model: it rebuilds targets, requests, the loop, the numerical methods and the controls, and
compares them with the records in `data/`.

```
cd code
pip install -r requirements.txt
python check_code.py
```

`python loop.py --help` and the section *Running* of [`code/README.md`](code/README.md) show how to start a new
trajectory against an OpenAI-compatible endpoint. Replies are sampled by the model, so a new run produces a new
trajectory; the trajectories in `data/` are the record of the study.

## Data files

| Path | Content |
|---|---|
| `data/targets.json` | Coefficients, seeds and normalization constants of targets A, B and C |
| `data/fixed_data.npz` | Fixed examples and the six initial weight vectors. `train`, `val` and `test` are the normalization reference set (4,096), the adaptation set (512) and the independent test set (512) |
| `data/trajectories_llm.npz` | The 36 LLM trajectories of the main study: weights `(1401, 25)` float32, adaptation loss `(1401,)`, and the reply number that produced each evaluated state |
| `data/trajectories_numerical.npz` | The 198 numerical runs over the common budget of 1,401 evaluations: weights, losses, and cumulative backward calls where gradients are used. Method `turbo` is TuRBO-1 with half-width 3 |
| `data/analysis_window.json` | Number of replies inside the 1,400-update window of each LLM trajectory, and the count of submitted vectors that equal the executed weights bit for bit |
| `data/reply_records.csv` | One row per reply in the windows: validity, kind of invalid reply, finish reason, token usage, loss before and after |
| `data/endpoints_all_methods.csv` | Best evaluated loss of each of the 234 runs |
| `data/same_state_candidates.csv` | The same-state comparisons: losses of the actual, reverse, three-point and clipped candidates and of the prior best |
| `data/function_risks.csv` | Integrated error and held-out MSE of the current and of the selected network of every run at fixed evaluation counts |
| `data/geometry/` | Output-matched coordinate diagnostics for the single-coordinate updates (`rms_geometry.csv`), the 25 stored coordinate minima of each state (`rms_minima.npz`: displacement, minimum loss, lower and upper end of the feasible interval), and the common-radius variant |
| `data/severe_events.csv` | The updates with a more than tenfold loss increase |
| `data/no_thinking/` | The same 36 trajectories with the model's reasoning disabled, first 500 valid updates: `trajectories.npz` and `reply_records.csv` in the formats above |
| `data/ablations/` | The three reduced interfaces (`no_structure`, `minimal_prompt`, `bare_interface`), 36 trajectories of 200 valid updates each: `trajectories.npz` with keys `<variant>__<run>__theta/loss/reply`, `reply_records.csv`, and in `requests/` the first request of target C, seed 42, Ledger for each variant |
| `data/feedback_intervention.csv`, `.npz` | The 200 states of the feedback intervention: run, update index, the recorded and the mirrored loss, and for each state the preceding weights, the current weights and the two replies (one row of NaN for an invalid reply) |
| `data/replication/` | The second controller (Section 7.3, Appendix K) on the 36 trajectories of the main study: `trajectories.npz` with keys `<condition>__<run>__theta/loss/reply` for the conditions `full` and `no_thinking` (first 500 valid updates) and `no_structure`, `minimal_prompt`, `bare_interface` (200 valid updates); `reply_records.csv` with one row per reply in these windows (`history_first` is 1 when the user message of the request lists the ledger before the current point); `feedback_intervention.csv` and `.npz` with the 400 replies to the states of `data/feedback_intervention.csv` (shown sign, validity, token usage, submitted weight vector); `case_records/` with the reply quoted in Appendix K (recorded reasoning, submitted JSON, loss before and after) |
| `data/pilot/` | The earlier pilot trajectory of the second controller (Appendix K.3): 913 evaluated weight vectors with their losses and the 512 adaptation examples (`qwen_pilot_states.npz`), one row per reply (`qwen_pilot_replies.csv`), and reference curves of Adam and NES from the same initial network (`qwen_pilot_references.csv`) |
| `data/error_case_states.npz` | Weight vectors of two reconstructed submission errors (C, seed 42, reply 506; A, seed 235, reply 780), at full precision |
| `data/reasoning_samples/` | The 216 sampled replies. `records/Sxxx.json` holds the recorded reasoning text, the submitted JSON and the preceding state; `records/Sxxx_request.json` is the complete request of samples S001 to S108; `sample_manifest.csv` lists the samples; `reviewed_final_plans.npz` holds the final plan read from each record; `review_outcomes.csv` the outcome of each reviewed update, the kind of any difference between plan and submission, and the earlier point a plan names as its baseline |
| `data/bayesopt/` | The Bayesian-optimization runs of Appendix G.3. `runs.csv` has one row per run: configuration, method (`turbo` or `gpbo`), half-width of the box around the initial network, points of the initial design, replicate of the generator seed, start, generator seed, evaluations, and the file that holds the run. `trajectories.npz` holds the 180 runs outside Section 4.3 with keys `<configuration>__<target>_seed<seed>__theta/loss`: `turbo_h6`, `turbo_h1.5`, `gpbo_h6`, `gpbo_h3` over 1,401 evaluations, and `turbo_h6_design10`, `turbo_h3_design10`, `gpbo_h6_replicate1`, `gpbo_h6_replicate2`, `gpbo_h3_replicate1`, `gpbo_h3_replicate2` over the first 201. Configuration `turbo_h3` is method `turbo` of `data/trajectories_numerical.npz` |
| `data/controls/` | One row per run of the sample-size, start-point, radius and handoff controls, including the handoff at a plateau or after 200 updates and the fixed handoff times (`adaptive_handoff_runs.csv`; policy `adaptive_K15` is the plateau rule, `fixed_Q25` to `fixed_Q200` hand off after that many evaluations) |
| `data/figure1_records/` | The two replies behind Figure 1 (target C, seed 232, replies 314 and 315) |
| `data/case_records/` | The replies quoted in Section 5.3 and Appendix H.2: recorded reasoning, submitted JSON, loss before and after |

## Conventions

Run identifiers have the form `<target>_seed<seed>_<method>`. The two history conditions appear under their
protocol names: `numerical` is Ledger and `dialogue` is Ledger+5. Array index 0 of a trajectory is the initial
network (evaluation Q = 1), so index 1400 is Q = 1401. Flat weight indices follow Table 9 of the manuscript:
0-7 input weights, 8-15 hidden biases, 16-23 output weights, 24 output bias.

## Scope

- `code/loop.py` runs the loop against a model endpoint. The numerical methods and controls are deterministic,
  or draw from generators whose seeds are fixed by the method and the start.
- Archived losses were computed in float32 by the original evaluator; a NumPy replay agrees to within a scaled
  deviation of 1e-5. The candidate losses of the same-state comparison come from the original evaluator.
- The stored coordinate minima in `data/geometry/` come from an exact piecewise-quadratic minimization that is
  not part of this repository.
- The control experiments are represented by one row per run; `code/controls.py` regenerates these rows, and
  `code/baselines.py` the long gradient run behind the attained upper bound on A.
- The request and reply files other than the released samples stay with the authors.
- The reasoning records that the paper quotes or reviews are in `data/reasoning_samples/records/`,
  `data/figure1_records/` and `data/case_records/`.
- The analysis scripts that compute the values, tables and figures of the paper from these records, and the file
  of those values, are not part of this repository. The scripts in `plotting/` import a helper module of the
  analysis scripts and read that file, so they document how each figure was drawn and do not run from this
  repository alone.

## License

The contents of this repository are released under the
[Creative Commons Attribution-NonCommercial 4.0 International License](https://creativecommons.org/licenses/by-nc/4.0/)
(CC BY-NC 4.0); the full text is in [`LICENSE`](LICENSE). You may use, share and adapt the material for
non-commercial purposes with appropriate credit. Commercial use requires prior written permission from the
authors.
