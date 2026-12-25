# 让大语言模型直接更新神经网络权重

**LLM Inference as a Learning Rule: Neural Weight Adaptation from Scalar Feedback** · Zihe Zhao、Yutao Yue

[**English**](README.md) · [arXiv:2612.22787](https://arxiv.org/abs/2612.22787) · [论文全文](https://arxiv.org/html/2612.22787v1) · [PDF](https://arxiv.org/pdf/2612.22787) · [快速上手](#快速上手) · [代码与数据](#代码与数据) · [引用](#引用)

**把 LLM 放在 Adam 的位置上，一条样本也不给它看，它能训练神经网络吗？** 我们固定 LLM 自身的权重，让它读取另一个网络的结构、历次权重和对应的损失，再直接写出这个小型 ReLU 网络的全部 25 个参数。评估器做一次前向计算，只返回一个数。LLM 看不到样本、标签、目标函数公式或梯度。

![从同一组初始权重出发，网络逐渐拟合出 A 的折点和 C 的平滑曲线，仍漏掉了 B 的多处振荡。](assets/weight-updates.zh-CN.gif)

*三次运行均使用 DeepSeek-V4.1-Flash、Ledger 和初始化种子 232。实线每 10 步展示一次当前网络的输出，虚线是仅供读者对照的目标函数。[查看原始权重和损失](data/trajectories_llm.npz)*

**36 条轨迹**都呈现相同的趋势。第 700 步的损失低于初始值，第 1,400 步的损失又低于第 700 步。在单独的配对实验中，向 DeepSeek 显示损失上升时，它有 **67.0%** 的回复会反向更新。显示损失下降时，这一比例为 **7.5%**。

## 损失真的会改变下一步吗？

[论文图 1](https://arxiv.org/html/2612.22787v1#S1.F1) 记录了一次转向。LLM 把一个输出权重从 **0.80 调低到 0.78**，损失上升了。下一步，它把同一个权重调高到 **0.90**，损失随即创下新低。可以直接查看[这几步的数值](figure_data/figure1_ledger_rows.csv)和第 [314](data/figure1_records/reply_314.json)、[315](data/figure1_records/reply_315.json) 次原始回复。

如果把损失上升改成等幅下降，LLM 还会转向吗？我们选取 [200 个已记录的状态](data/feedback_intervention.csv)，每个状态用同一个采样种子问两次。两次请求只改最新的损失值，保留变化幅度，翻转变化方向。只有下一步仍然只改上次那个参数、且方向相反，才计为一次反向更新。

| 反向更新率 | 显示上升 | 显示下降 |
| --- | ---: | ---: |
| [DeepSeek-V4.1-Flash](https://arxiv.org/html/2612.22787v1#S5.SS1) | **67.0%** (134/200) | **7.5%** (15/200) |
| [Qwen3.8-27B](https://arxiv.org/html/2612.22787v1#S7.SS3) | **22.5%** (45/200) | **4.0%** (8/200) |

看到损失上升时，两款模型都更常反向更新。按表中全部请求汇总，DeepSeek 的反向更新率相差 **59.5 个百分点**，分母包含无效回复。先按初始化种子分别计算差值，再对六个差值取平均，得到 59.6 个百分点（95% 区间 54.1–65.4）。这项干预只考察紧接着的一步。

<details>
<summary>用 NumPy 从模型提交的权重算出表中四个计数</summary>

完成[快速上手](#快速上手)里的环境准备后，在仓库根目录运行。入选状态的上一步都只改了一个参数，损失变化幅度大于零且不超过 1%。[选点代码](code/intervention.py)从 18 条 Ledger 轨迹中选出损失上升和下降各 100 个状态。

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

按表格顺序，输出为 `134 15` 和 `45 8`。

</details>

## 如何用 LLM 做无梯度优化

LLM 在推理时决定另一个网络的权重往哪个方向改、改多少。任务反馈全部来自逐次评估得到的标量损失，这是一种**零阶优化（zeroth-order optimization）**。

1. **读取历史。** [Ledger](code/interface.py) 列出每组已评估的权重和对应损失。提示词还包含网络结构、由权重算出的结构描述和策略提示。Ledger+5 额外保留最近至多五轮交互。
2. **写出全部参数。** LLM 用一个 JSON 对象提交四个张量。[执行器](code/loop.py)只读取最终的 JSON。回复无效时，网络保持原样，也不消耗目标函数评估次数。
3. **评估一次。** [评估器](code/network.py)载入每组有效权重，在固定的 512 个样本上计算均方误差（MSE），重复提交也照常评估。即使损失升高，下一步也从这组新权重继续。整个循环没有自动回滚、反向传播或预设学习率。

**走错一步，能自己修正吗？** 主实验中有 [31 次更新](data/severe_events.csv)使损失升至原来的 10 倍以上。其中 26 次在下一次评估时就回到了原来的水平或更低，[全部 31 次都在随后三次评估内恢复](https://arxiv.org/html/2612.22787v1#S6.F5)。

**和 Adam 相比怎么样？** 我们从相同的初始权重出发，对比了 11 种数值优化器。每次运行均有 1,401 次目标函数评估，含初始评估，Adam 和 L-BFGS 还使用梯度。LLM 往往能在前期迅速降低损失。取每次运行的最低损失，再对六个起点求平均，目标 A 上 Adam 最低，B 和 C 上 L-BFGS 最低。两种方法的计算成本都远低于 LLM。主实验中，LLM 每次有效更新平均消耗约 18.3 万个输入和输出 token。[方法对比](https://arxiv.org/html/2612.22787v1#S4.SS3) · [成本与局限](https://arxiv.org/html/2612.22787v1#S8)

## 快速上手

只需 Python 和 NumPy 就能查看已记录的轨迹，无需下载模型、使用 GPU 或配置 API 密钥。

```bash
git clone https://github.com/dishierweidu/llm-inference-as-a-learning-rule.git
cd llm-inference-as-a-learning-rule
python -m pip install numpy
```

在仓库根目录用 Python 运行下面的代码，查看上面那次转向，再核对所有轨迹在初始、第 700 步和第 1,400 步的损失。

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

第 1 次评估（`Q=1`）对应数组下标 0，保存的是初始网络。列下标从零开始，索引 21 对应输出权重 `v5`。最后一行比较三个时点的**当前损失**，中途升高的损失也完整保留在轨迹中。

<details>
<summary>重跑基线、核验归档或接入模型开始新实验</summary>

建议在 Python 3.13 的新虚拟环境中安装[实验锁定的依赖版本](code/requirements.txt)。以下命令均从仓库根目录运行。

```bash
python -m pip install -r code/requirements.txt
python code/intervention.py
python code/baselines.py --method adam --target C --seed 232
```

选点脚本应复现全部 200 个状态。Adam 的初始 MSE 为 0.921657，在 1,401 次评估内取得的最低 MSE 约为 0.001352。若要进一步离线核验归档，可在仓库根目录运行 `python code/check_code.py`。脚本会重跑数值方法，在工作目录生成 `check_report.txt`。

如需启动新轨迹，请把 `CHAT_URL` 设为兼容 OpenAI 的完整聊天补全接口地址，把 `MODEL` 设为模型 ID。如果服务需要密钥，再设置 `CONTROLLER_API_KEY`。以下命令最多调用模型五次，可能产生费用。输出目录须使用尚未创建的新路径。

```bash
python code/loop.py --url "$CHAT_URL" --model "$MODEL" \
  --target C --seed 232 --history ledger --updates 3 --max-replies 5 --out run_C232
```

接口返回的模型 ID 须与请求一致。模型会重新采样，新轨迹可能与归档不同。更多用法见[代码说明](code/README.md#running)。

</details>

## 代码与数据

主实验涵盖 **3 个目标函数 × 6 组初始权重 × 2 种历史条件**。每条轨迹执行 1,400 次有效更新，共 [50,400 次](data/analysis_window.json)。Qwen 也从相同起点出发，在两种历史条件下各运行 500 步，并重复了全部反馈干预。

| 想了解的内容 | 直接查看 |
| --- | --- |
| 一次决策从输入到输出的全过程 | [完整请求](data/reasoning_samples/records/S004_request.json) · [原始回复](data/reasoning_samples/records/S004.json) · [216 份推理记录样本](data/reasoning_samples/sample_manifest.csv) |
| 逐步检查更新 | [LLM 轨迹](data/trajectories_llm.npz) · [逐次回复日志](data/reply_records.csv) · [每 100 步统计](figure_data/blocks_of_100_updates.csv) |
| 与 198 次数值优化运行比较 | [全部 234 次运行的结果](data/endpoints_all_methods.csv) · [数值优化轨迹](data/trajectories_numerical.npz) · [独立测试误差](data/function_risks.csv) |
| 消融与对照实验 | [关闭推理](data/no_thinking/) · [精简提示词](data/ablations/) · [Qwen 复现](data/replication/) · [数值对照](data/controls/) |
| 实现细节 | [代码说明](code/README.md) · [提示词及解析](code/interface.py) · [训练循环](code/loop.py) · [数值基线](code/baselines.py) · [贝叶斯优化](code/bayesopt.py) |

<details>
<summary>文件格式、补充实验与公开范围</summary>

- [目标函数](data/targets.json)与[固定数据](data/fixed_data.npz)中包含六组初始权重。`train` 的 4,096 个样本用于确定归一化常数，`val` 的 512 个样本用于计算适应过程中的损失，`test` 的 512 个样本用于独立测试。
- 运行标识为 `<target>_seed<seed>_<method>`。LLM 数据中的 `numerical` 对应 Ledger，`dialogue` 对应 Ledger+5。主实验数组后缀为 `__theta`（1,401 × 25）、`__loss` 和 `__reply`。展平后，下标 0–7 为输入权重，8–15 为隐藏层偏置，16–23 为输出权重，24 为输出偏置。数值优化归档还记录累计反向传播次数。
- [同状态候选比较](data/same_state_candidates.csv)覆盖原始、反向、三点拟合及裁剪后的提案。[坐标分析](data/geometry/)包含两种半径定义下预先算好的最小值。仓库未收录求精确最小值的程序。
- 关闭推理的实验每条 500 步，三种精简提示词的实验每条 200 步。[Qwen 复现](data/replication/)覆盖上述条件、完整提示词下的 500 步和配对干预结果。另有一条[早期 Qwen 试验轨迹](data/pilot/)，含 913 组评估过的权重。
- [贝叶斯优化补充实验](data/bayesopt/)改变搜索范围、初始设计和随机种子。主实验中的 `turbo` 是半宽为 3 的 TuRBO-1。[对照表](data/controls/)涵盖样本量、起点、半径和优化器交接时机，可用[对照实验代码](code/controls.py)重新生成。
- [推理记录样本](data/reasoning_samples/)含 108 份完整请求、人工核对的计划和结果。[图 1 回复](data/figure1_records/)、[案例记录](data/case_records/)和[两次提交错误的重建](data/error_case_states.npz)单独保存。公开仓库提供逐次回复的元数据及部分原文。
- [绘图数据](figure_data/)包括损失曲线、连续同向更新和损失恢复记录。[绘图脚本](plotting/)依赖仓库以外的分析模块和统计结果，无法单独运行。归档损失使用 float32，NumPy 重算时可能有微小差异。

</details>

## 引用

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

## 许可

代码、数据和文档采用 [CC BY-NC 4.0](LICENSE)。非商业使用请注明作者、附上[许可链接](https://creativecommons.org/licenses/by-nc/4.0/)并说明所做修改。商业使用须事先取得作者的书面许可。
