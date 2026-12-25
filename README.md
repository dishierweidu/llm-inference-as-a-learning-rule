# LLM Inference as a Learning Rule

**Neural Weight Adaptation from Scalar Feedback** · Zihe Zhao and Yutao Yue

[**简体中文**](README.zh-CN.md) · [arXiv:2612.22787](https://arxiv.org/abs/2612.22787) · [Paper (HTML)](https://arxiv.org/html/2612.22787v1) · [PDF](https://arxiv.org/pdf/2612.22787) · [Quick start](#quick-start) · [Code and data](#code-and-data) · [Citation](#citation)

**Can an LLM train a neural network without seeing a single example?** We use a fixed-weight LLM as an optimizer in place of Adam. It reads the network architecture, past weights and scalar losses, then writes all 25 parameters of a small ReLU network. The evaluator runs a forward pass and returns one number. The LLM never sees the examples, labels, target formula or gradients.

![Three runs from the same initial weights. The network tracks the bends of A and the smooth curve of C, but misses many oscillations of B.](assets/weight-updates.gif)

*DeepSeek-V4.1-Flash, Ledger, seed 232. The solid lines show the current networks every 10 updates. The dashed targets are hidden from the LLM. [Recorded weights and losses](data/trajectories_llm.npz)*

In **all 36 runs**, loss was lower at step 700 than at initialization, and lower again at step 1,400. In a separate paired test, DeepSeek reversed its previous move **67.0%** of the time when shown a loss increase, versus **7.5%** when shown a decrease.

## Does the loss change the next move?

In [Figure 1](https://arxiv.org/html/2612.22787v1#S1.F1), the LLM lowered one output weight from **0.80 to 0.78**. The loss went up. On its next turn the LLM raised that weight to **0.90**, setting a new low. You can inspect [the loss history](figure_data/figure1_ledger_rows.csv) and the original replies [314](data/figure1_records/reply_314.json) and [315](data/figure1_records/reply_315.json).

Would the model still turn around if a bad move looked good? We sent each of [200 recorded states](data/feedback_intervention.csv) twice with the same sampling seed. We changed only the latest loss, turning a rise into a fall of the same size or vice versa. A reversal means changing only the same parameter again, in the opposite direction.

| LLM as optimizer | Shown a loss increase | Shown a loss decrease |
| --- | ---: | ---: |
| [DeepSeek-V4.1-Flash](https://arxiv.org/html/2612.22787v1#S5.SS1) | **67.0%** (134/200) | **7.5%** (15/200) |
| [Qwen3.8-27B](https://arxiv.org/html/2612.22787v1#S7.SS3) | **22.5%** (45/200) | **4.0%** (8/200) |

Both models reversed more often when shown a rise. For DeepSeek, the gap is **59.5 percentage points** pooling all requests, including invalid replies. Giving each of the six initializations equal weight yields 59.6 points (95% interval 54.1–65.4). The intervention tests the next move only.

<details>
<summary>Reproduce the four counts from the submitted weights with NumPy</summary>

Run from the repository root after the [quick start](#quick-start). Each state follows a single-parameter update that changed the loss by at most 1%. The [selection code](code/intervention.py) draws 100 rises and 100 falls from the 18 Ledger runs. A proposal counts only if its one changed coordinate moves against the preceding step.

```python
import csv
import numpy as np

with open("data/feedback_intervention.csv") as f:
    rise = np.array([row["recorded_change"] == "rise" for row in csv.DictReader(f)])

states = np.load("data/feedback_intervention.npz")
step = states["current"] - states["previous"]

def reverses(proposal):
    move = proposal - states["current"]
    one = np.count_nonzero(move, axis=1) == 1
    return one & ((move * step).sum(axis=1) < 0)

for folder in ["data", "data/replication"]:
    with np.load(f"{folder}/feedback_intervention.npz") as replies:
        actual = reverses(replies["proposal_recorded_loss"])
        flipped = reverses(replies["proposal_flipped_loss"])
    print(np.where(rise, actual, flipped).sum(), np.where(rise, flipped, actual).sum())
```

Expected counts in the order shown above are `134 15` and `45 8`.

</details>

## How the training loop works

The LLM performs **gradient-free optimization** in the weight space of a separate network. This is zeroth-order optimization. The only task feedback is a scalar loss. The LLM chooses both the direction and size of each update.

1. **Read the history.** [Ledger](code/interface.py) includes every evaluated weight vector and loss, the architecture, a description derived from the weights and strategy guidance. Ledger+5 adds up to five recent exchanges.
2. **Write the next network.** The LLM returns four tensors in one JSON object. The [executor](code/loop.py) reads the final JSON only. Invalid replies leave the network unchanged and cost no objective evaluation.
3. **Evaluate once.** The [evaluator](code/network.py) loads every valid vector, including repeats, and computes mean squared error (MSE) on 512 fixed examples. The next step starts from that vector even if the loss rose. There is no automatic rollback, backpropagation or preset learning rate in this loop.

**What happens after a bad step?** In the main runs, [31 updates](data/severe_events.csv) raised the loss to more than 10 times its previous value. In 26 cases the next evaluation returned to or below the pre-spike loss. [All 31 recovered within three evaluations](https://arxiv.org/html/2612.22787v1#S6.F5).

**How does this compare with Adam?** We compared 11 numerical optimizers from the same starts at 1,401 objective evaluations each, including initialization. Adam and L-BFGS also used gradients. The LLM often made fast early progress. Averaging the best loss from each start, Adam finished lowest on A and L-BFGS on B and C. Both used far less compute than the LLM. The main LLM runs averaged about 183,000 input and output tokens per valid update. [Comparison](https://arxiv.org/html/2612.22787v1#S4.SS3) · [Costs and limitations](https://arxiv.org/html/2612.22787v1#S8)

## Quick start

To inspect the recorded runs you only need Python and NumPy. No model, GPU or API key is required.

```bash
git clone https://github.com/dishierweidu/llm-inference-as-a-learning-rule.git
cd llm-inference-as-a-learning-rule
python -m pip install numpy
```

Run this in Python from the repository root to read the example above and check the three loss checkpoints across all runs.

```python
import numpy as np

with np.load("data/trajectories_llm.npz") as runs:
    theta = runs["C_seed232_numerical__theta"]
    loss = runs["C_seed232_numerical__loss"]
    for q in (313, 314, 315):
        print(f"Q={q}  v5={theta[q-1, 21]:.2f}  MSE={loss[q-1]:.6f}")

    losses = np.stack([runs[k] for k in runs.files if k.endswith("__loss")])
    improved = (losses[:, 1400] < losses[:, 700]) & (losses[:, 700] < losses[:, 0])
    print(f"{improved.sum()}/{len(losses)}")
```

```text
Q=313  v5=0.80  MSE=0.197163
Q=314  v5=0.78  MSE=0.198800
Q=315  v5=0.90  MSE=0.190134
36/36
```

Evaluation `Q=1` is the initial network at array index 0. Column 21 is output weight `v5`, counting from zero. The final line checks the **current** loss at each checkpoint, so temporary increases remain visible in the data.

<details>
<summary>Run a baseline, verify the archive or start a new LLM run</summary>

Use Python 3.13 for the [pinned environment](code/requirements.txt). Run these commands from the repository root in a fresh virtual environment.

```bash
python -m pip install -r code/requirements.txt
python code/intervention.py
python code/baselines.py --method adam --target C --seed 232
```

The first script should reproduce all 200 selected states. Adam starts at MSE 0.921657 and reaches a best MSE of about 0.001352 in 1,401 evaluations. For the broader offline checks, run `python code/check_code.py` from the repository root. The script reruns numerical methods and writes `check_report.txt` in the working directory.

For a new trajectory, set `CHAT_URL` to a full OpenAI-compatible chat completions URL, `MODEL` to its model ID and `CONTROLLER_API_KEY` if required. The following command makes up to five model calls and needs a new output directory. Calls may incur charges.

```bash
python code/loop.py --url "$CHAT_URL" --model "$MODEL" \
  --target C --seed 232 --history ledger --updates 3 --max-replies 5 --out run_C232
```

The endpoint must return the requested model ID. New replies are sampled and can differ from the archive. See the [implementation guide](code/README.md#running) for more options.

</details>

## Code and data

The main study covers **3 target functions × 6 initializations × 2 history conditions**. Each of the 36 runs contains 1,400 valid updates, for a total of [50,400 executed proposals](data/analysis_window.json). Qwen ran for 500 updates from each of the same starts under both history conditions and repeated the feedback intervention.

| What to explore | Files |
| --- | --- |
| Follow one decision from prompt to reply | [Full request](data/reasoning_samples/records/S004_request.json) · [Recorded reply](data/reasoning_samples/records/S004.json) · [216 sampled reasoning records](data/reasoning_samples/sample_manifest.csv) |
| Inspect individual steps | [LLM trajectories](data/trajectories_llm.npz) · [Reply log](data/reply_records.csv) · [100-update blocks](figure_data/blocks_of_100_updates.csv) |
| Compare against 198 numerical runs | [All 234 endpoints](data/endpoints_all_methods.csv) · [Numerical trajectories](data/trajectories_numerical.npz) · [Held-out error](data/function_risks.csv) |
| Explore the controls | [Reasoning off](data/no_thinking/) · [Reduced prompts](data/ablations/) · [Qwen replication](data/replication/) · [Numerical controls](data/controls/) |
| Inspect the implementation | [Code guide](code/README.md) · [Prompt and parser](code/interface.py) · [Training loop](code/loop.py) · [Baselines](code/baselines.py) · [Bayesian optimization](code/bayesopt.py) |

<details>
<summary>File formats, additional experiments and release scope</summary>

- [Targets](data/targets.json) and [fixed arrays](data/fixed_data.npz) include the six initial networks. `train` is the 4,096-example normalization reference, `val` is the 512-example adaptation set, and `test` is an independent set of 512 examples.
- Run keys follow `<target>_seed<seed>_<method>`. For LLMs, `numerical` means Ledger and `dialogue` means Ledger+5. The main arrays end in `__theta` (1,401 × 25), `__loss` and `__reply`. Flat indices 0–7 are input weights, 8–15 hidden biases, 16–23 output weights and 24 the output bias. The numerical archive also tracks cumulative backward calls.
- [Same-state alternatives](data/same_state_candidates.csv) compare actual, reversed, three-point and clipped proposals. [Coordinate diagnostics](data/geometry/) include precomputed minima under two radius conventions. The exact minimization routine is outside this release.
- Reasoning-off runs cover 500 updates. Each of the three reduced prompts covers 200. [Replication data](data/replication/) include both, the full-prompt 500-update runs and the paired requests' outcomes. A [separate Qwen pilot](data/pilot/) has 913 evaluated vectors.
- [Additional Bayesian optimization runs](data/bayesopt/) vary the search box, initial design and generator seed. The main comparison uses TuRBO-1 with half-width 3 (`turbo`). [Control tables](data/controls/) cover sample size, starting point, radius and handoff. [Control code](code/controls.py) regenerates these summaries.
- The [reasoning samples](data/reasoning_samples/) include 108 full requests, reviewed plans and outcomes. [Figure 1](data/figure1_records/), [case studies](data/case_records/) and [two reconstructed errors](data/error_case_states.npz) have separate files. The public archive includes reply metadata and selected full texts.
- [Figure data](figure_data/) include the learning curves, streaks and recoveries. The [plotting scripts](plotting/) require analysis helpers and derived values outside this repository. The archived losses use float32. NumPy replay can differ slightly.

</details>

## Citation

```bibtex
@misc{zhao2026llminference,
  title         = {{LLM} Inference as a Learning Rule: Neural Weight Adaptation from Scalar Feedback},
  author        = {Zihe Zhao and Yutao Yue},
  year          = {2026},
  eprint        = {2612.22787},
  archivePrefix = {arXiv},
  primaryClass  = {cs.AI},
  url           = {https://arxiv.org/abs/2612.22787}
}
```

## License

[CC BY-NC 4.0](LICENSE) covers the code, data and documentation. For non-commercial reuse, credit the authors, link to the [license](https://creativecommons.org/licenses/by-nc/4.0/) and indicate any changes. Commercial use requires prior written permission from the authors.
