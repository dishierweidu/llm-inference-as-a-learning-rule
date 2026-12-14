# Supplementary material

Data snapshot, analysis scripts and experiment code for *LLM Inference as a Learning Rule: Neural Weight Adaptation from Scalar Feedback*.

The archive contains the numerical records behind the manuscript and the scripts that compute its reported
values, tables and figures from those records. The analysis window of the main study is the first 1,400 valid
updates of every LLM trajectory, that is 1,401 evaluated networks including the initial one, and 1,401 evaluations
of every numerical run. The scripts need Python 3.9 or later and NumPy; nothing else is imported.
The implementation of the experiments is in `code/`, with its own requirements and its own check against
the data (`code/README.md`).

```
cd scripts
python run_all.py
```

`run_all.py` runs the twenty scripts in order (a few minutes on a laptop), prints one line per value with the
recomputed value next to the value printed in the manuscript, and writes `verification_report.txt`.
The report shipped here was produced by that command. Each script can also be run on its own.

`reported_values.json` holds the values as they appear in the manuscript, keyed by script and by the label printed
for each value. A label begins with the section, table or figure that the value belongs to; the value of a section
of the main text may be printed in that section or in the appendix to which the section points. The manuscript's numbers were typeset from this file, and a normal run compares each recomputed
value with it. Values that are fixed expectations (identities, counts of unchanged files, facts about single
recorded replies) are written in the scripts themselves.

## What is included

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
| `data/replication/` | The second controller (Section 7.3, Appendix K) on the 36 starts of the main study: `trajectories.npz` with keys `<condition>__<run>__theta/loss/reply` for the conditions `full` and `no_thinking` (first 500 valid updates) and `no_structure`, `minimal_prompt`, `bare_interface` (200 valid updates); `reply_records.csv` with one row per reply in these windows (`history_first` is 1 when the user message of the request lists the ledger before the current point); `feedback_intervention.csv` and `.npz` with the 400 replies to the states of `data/feedback_intervention.csv` (shown sign, validity, token usage, submitted weight vector); `case_records/` with the reply quoted in Appendix K (recorded reasoning, submitted JSON, loss before and after) |
| `data/pilot/` | The earlier pilot trajectory of the second controller (Appendix K.3): 913 evaluated weight vectors with their losses and the 512 adaptation examples (`qwen_pilot_states.npz`), one row per reply (`qwen_pilot_replies.csv`), and reference curves of Adam and NES from the same initial network (`qwen_pilot_references.csv`) |
| `data/error_case_states.npz` | Weight vectors of two reconstructed submission errors (C, seed 42, reply 506; A, seed 235, reply 780), at full precision |
| `data/reasoning_samples/` | The 216 sampled replies. `records/Sxxx.json` holds the recorded reasoning text, the submitted JSON and the preceding state; `records/Sxxx_request.json` is the complete request of samples S001 to S108; `sample_manifest.csv` lists the samples; `reviewed_final_plans.npz` holds the final plan read from each record; `review_outcomes.csv` the outcome of each reviewed update, the kind of any difference between plan and submission, and the earlier point a plan names as its baseline |
| `data/bayesopt/` | The Bayesian-optimization runs of Appendix G.3. `runs.csv` has one row per run: configuration, method (`turbo` or `gpbo`), half-width of the box around the initial network, points of the initial design, replicate of the generator seed, start, generator seed, evaluations, and the file that holds the run. `trajectories.npz` holds the 180 runs outside Section 4.3 with keys `<configuration>__<target>_seed<seed>__theta/loss`: `turbo_h6`, `turbo_h1.5`, `gpbo_h6`, `gpbo_h3` over 1,401 evaluations, and `turbo_h6_design10`, `turbo_h3_design10`, `gpbo_h6_replicate1`, `gpbo_h6_replicate2`, `gpbo_h3_replicate1`, `gpbo_h3_replicate2` over the first 201. Configuration `turbo_h3` is method `turbo` of `data/trajectories_numerical.npz` |
| `data/controls/` | One row per run of the sample-size, start-point, radius and handoff controls, including the handoff at a plateau or after 200 updates and the fixed handoff times (`adaptive_handoff_runs.csv`; policy `adaptive_K15` is the plateau rule, `fixed_Q25` to `fixed_Q200` hand off after that many evaluations) |
| `data/figure1_records/` | The two replies behind Figure 1 (target C, seed 232, replies 314 and 315) |
| `data/case_records/` | The replies quoted in Section 5.3 and Appendix H.2: recorded reasoning, submitted JSON, loss before and after |
| `figure_data/` | Derived tables written by the scripts: per-block statistics, best loss at block ends, the streaks, the streak drawn in Figure 4, the aligned recoveries of Figure 5, and the values drawn in Figure 1 |
| `plotting/` | Matplotlib scripts of the data figures; `sh plotting/make_all_figures.sh` regenerates them (needs Matplotlib) |
| `code/` | The implementation of the experiments: request construction and reply validation (`interface.py`), the adaptation loop (`loop.py`), targets and evaluator, the feedback intervention, the eleven numerical methods (`baselines.py`, `bayesopt.py`), the numerical controls (`controls.py`), and `check_code.py`, which verifies all of it against `data/`; `check_report.txt` is its output on this archive |
| `reported_values.json` | The values printed in the manuscript |
| `verification_report.txt` | Output of `run_all.py` on this snapshot |
| `MANIFEST.sha256` | SHA-256 of every file in the archive |

Run identifiers have the form `<target>_seed<seed>_<method>`. The two history conditions appear under their
protocol names: `numerical` is Ledger and `dialogue` is Ledger+5. Array index 0 of a trajectory is the initial
network (evaluation Q = 1), so index 1400 is Q = 1401. Flat weight indices follow Table 9 of the manuscript:
0-7 input weights, 8-15 hidden biases, 16-23 output weights, 24 output bias.

## Scope of the scripts

- The analysis scripts call no model. `code/loop.py` runs the loop against a model endpoint; replies are sampled,
  so a new run produces new trajectories.
- The stored geometric minima are checked for feasibility and against a grid; the exact piecewise-quadratic
  minimization that produced them and the rescaling check of Appendix E.3 are outside the archive.
- Archived losses were computed in float32 by the original evaluator. The NumPy replays agree to within a
  scaled deviation of 1e-5; candidate losses of the same-state comparison come from the original evaluator.
- The control experiments are represented by one row per run; `code/controls.py` regenerates these rows, and
  `code/baselines.py` the long gradient run behind the attained upper bound on A. The request and reply files
  other than the released samples stay with the authors.
- Statements about the content of reasoning text rest on reading the records in `data/reasoning_samples/records/`,
  `data/figure1_records/` and `data/case_records/`; the scripts check the numerical side and the quoted phrases.
