<h2 align="center">ActiveLook: Progressive Multi-Scale Active Perception for Long Video Reasoning</h2>

<p align="center">
  <a href="https://arxiv.org/"><img src="https://img.shields.io/badge/arXiv-Coming%20Soon-red"></a>
  <a href="https://github.com/xuan2915/ActiveLook"><img src="https://img.shields.io/badge/GitHub-ActiveLook-blue"></a>
  <img src="https://img.shields.io/badge/License-BSD--3--Clause-green">
  <img src="https://img.shields.io/badge/Under%20Review-orange">
</p>

> **TL;DR:** ActiveLook is a query-guided progressive multi-scale inference framework built on the frozen VideoMind Grounder and Verifier adapters and shared Qwen2-VL backbone, deciding before decoding when to invoke a high-spatial view and reranking verified proposals by Verifier-weighted temporal support.

---

## 📌 Overview

ActiveLook uses the question to decide where to look and how much visual detail to sample. When the question gives a video timestamp, local frame changes help refine the event boundaries. Otherwise, ActiveLook samples standard and high-temporal views and adds a high-spatial view when the question mentions visual details. It then uses agreement among verified proposals to select an evidence interval.

The Answerer scores the same frames twice, once with the choices in their original order and once in reverse. ActiveLook aligns the two sets of scores by answer choice and combines them separately for each question. The ActiveLook results below use this procedure at both model sizes across all four benchmarks. See the [evaluation guide](docs/revision-evaluation.md) for the scoring rule and reference results.

ActiveLook uses the frozen VideoMind Grounder and Verifier adapters for visual localization. The backbone scores the answer choices with adapters disabled.

<p align="center">
  <img width="800" src="assets/architecture.svg">
  <br>
  <i>Overview of the ActiveLook inference framework. ActiveLook first checks for a valid explicit video timestamp and refines local boundaries along the orange branch when present. On the visual grounding route, it runs the standard and high-temporal views and adds the high-spatial view (dashed path) when a visual-detail term matches the question stem. Shortlisted proposals are verified and reranked by temporal support, and the Answerer constructs a window around the selected interval and scores both option orders on the same frames.</i>
</p>

---

## 📊 Main Results

The **ActiveLook** rows below use both localization routes (`--revision combined`) together with the single-question symmetric two-order answer scoring rule (`revision/single_symmetric.py`) documented in [`docs/revision-evaluation.md`](docs/revision-evaluation.md). VideoMind rows report the published baseline results.

| Model | CG-Bench mini (Long Acc. / mIoU / R / A) | Video-MME (2,700) | MLVU Dev M-Avg (2,174) | LVBench (1,549) |
| :--- | :---: | :---: | :---: | :---: |
| VideoMind-2B | 31.00 / 5.94 / 8.50 / 4.02 | 55.4 | 58.7 | 35.4 |
| **ActiveLook-2B** | **34.97 / 8.47 / 12.47 / 6.11** | **57.04** | **59.06** | **40.87** |
| VideoMind-7B | 38.40 / 7.10 / 9.93 / 4.67 | 58.2 | 64.4 | 40.8 |
| **ActiveLook-7B** | **40.90 / 10.34 / 14.95 / 7.93** | **63.93** | **64.80** | **46.16** |

> **Protocol Note:** Explicit time-cue parsing runs across all four benchmarks, matching **118** questions on CG-Bench mini, **6** on Video-MME, **0** on MLVU Dev, and **205** on LVBench; all remaining queries use visual grounding. On CG-Bench mini across all 3,000 questions, **visual grounding alone** reaches **34.10 / 7.21 / 10.58 / 5.24** (2B) and **40.20 / 9.09 / 13.03 / 7.01** (7B). Relative to fixed three-view sampling on visual-search queries, question-dependent view selection reduces requested Grounder views by **22.10%** on CG-Bench (2,882 visual queries), **30.23%** on Video-MME (2,694), **28.18%** on MLVU Dev (2,174), and **26.76%** on LVBench (1,344).

---

## 🆕 Method Components

The inference pipeline is implemented across [`videomind/eval/infer_auto.py`](videomind/eval/infer_auto.py) and [`revision/`](revision/).

### Multi-Scale Grounding Views

| View | FPS | Max Frames | Pixel Area per Frame | Usage |
| :--- | ---: | ---: | :---: | :--- |
| `standard` | 1.0 | 150 | 36–64 × 28² px | Always active on visual route |
| `high_temporal` | 1.5 | 200 | 32–56 × 28² px | Always active on visual route |
| `high_spatial` | 0.8 | 120 | 48–80 × 28² px | On demand (`g(q) = 1`) |

- **Question-Dependent View Selection ([`revision/frozen.py`](revision/frozen.py)):** Checks whole-word matches in the lowercased question stem prior to answer options against 18 visual-detail terms (`letter`, `letters`, `word`, `words`, `color`, `colour`, `text`, `written`, `screen`, `sign`, `read`, `shape`, `pattern`, `clothes`, `wearing`, `image`, `logo`, `number`). When no term matches (`g(q) = 0`), both frame decoding and Grounder inference for `high_spatial` are skipped.
- **Cross-Scale Pooling & Temporal Support Reranking ([`revision/frozen.py`](revision/frozen.py)):** Collects up to 10 proposals per executed view in Table I order, deduplicates overlapping intervals at `tIoU > 0.90`, scores up to the first 20 retained intervals with the Verifier adapter, and reranks candidates by Verifier-weighted in-window coverage while preserving predicted Grounder boundaries.
- **Explicit Temporal Cue Refinement ([`revision/temporal.py`](revision/temporal.py)):** The parser skips timestamp matching when the question contains the terms “clock”, “timer”, “game time”, or “scoreboard”. For matched time cues within $[0, T]$, we convert the cue duration to a nominal frame count at 3 fps to set the initial window width. We then compute RGB differences between consecutive decoded frames near the cue (resized to 64 × 36 pixels) to refine each boundary.
- **Single-Question Two-Order Answer Scoring ([`revision/answer_orders.py`](revision/answer_orders.py), [`revision/single_symmetric.py`](revision/single_symmetric.py)):** The backbone evaluates the answering window with adapters disabled in both original and reversed option orders, aligns both probability vectors back to the original option indices, and combines them per question. See [`docs/revision-evaluation.md`](docs/revision-evaluation.md) for the exact scoring equations and evaluation protocol.

---

## 🏗️ Repository Structure

```
ActiveLook/
├── assets/
│   └── architecture.svg       # Vector architecture diagram
├── docs/
│   └── revision-evaluation.md # Full reproduction guide, scoring rule, metrics & version history
├── revision/
│   ├── frozen.py              # ⭐ Question gate & temporal support reranking
│   ├── temporal.py            # ⭐ Explicit timestamp parsing & local frame-difference refinement
│   ├── answer_orders.py       # ⭐ Two-order Answerer probability collection (adapters disabled)
│   ├── single_symmetric.py    # ⭐ Current single-question symmetric two-order scorer
│   ├── two_order_example.py   # ⭐ Runnable bridge: output.json -> two-order JSONL -> final answer
│   ├── uniform.py             # Legacy archival calibration scorer
│   ├── replay.py              # Paired localization replay on retained visual outputs
│   └── test_revision.py       # Unit tests for all revision decision rules and two-order bridge
├── videomind/
│   ├── constants.py           # Role prompts (Planner, Grounder, Verifier, Answerer)
│   ├── conversation.py        # Conversation utilities
│   ├── dataset/               # Dataset loaders and preprocessors
│   ├── eval/
│   │   ├── infer_auto.py      # ⭐ Core: Original, visual, and combined multi-scale inference
│   │   ├── eval_auto.py       # Evaluation metric computation (localization & single-pass QA)
│   │   ├── infer_qvhighlights.py
│   │   └── eval_qvhighlights.py
│   ├── model/                 # Model builder and LoRA architecture
│   ├── train/                 # Training routines
│   └── utils/                 # I/O, parsing, subtitle loading
├── scripts/
│   ├── evaluation/            # Evaluation shell scripts (2B and 7B)
│   ├── finetune/              # Fine-tuning scripts
│   ├── pretrain/              # Pretraining scripts
│   └── zero*.json             # DeepSpeed ZeRO configs
├── requirements.txt
├── setup.cfg
└── LICENSE
```

---

## 📦 Installation

### Prerequisites
- Python ≥ 3.10 (verified with Python 3.10, PyTorch 2.5.1, CUDA 12.4, Transformers 4.45.2, PEFT 0.14.0, PyAV 17.1.0)
- CUDA ≥ 11.8 (NVIDIA GPU) or supported Ascend NPU
- PyTorch ≥ 2.0 (PyAV (`pip install av`) is required for `--revision combined` local frame decoding)

### Install

```bash
git clone https://github.com/xuan2915/ActiveLook.git
cd ActiveLook
pip install -r requirements.txt
# Required for --revision combined (local frame decoding for boundary refinement)
pip install av
```

---

## 🚀 Quick Start

### Model & Data Preparation

Download the pretrained VideoMind weights (containing the frozen `grounder`, `verifier`, and `planner` adapters over the shared Qwen2-VL backbone):

```bash
mkdir -p model_zoo
# VideoMind-2B
hf download yeliudev/VideoMind-2B --local-dir model_zoo/VideoMind-2B

# VideoMind-7B (optional)
hf download yeliudev/VideoMind-7B --local-dir model_zoo/VideoMind-7B
```

For CG-Bench mini, place the [VideoMind evaluation annotations](https://huggingface.co/datasets/yeliudev/VideoMind-Dataset) and authorized benchmark videos under the repository root as expected by [`videomind/dataset/sub_classes/cgbench.py`](videomind/dataset/sub_classes/cgbench.py):

```text
data/cgbench/cgbench_mini.json
data/cgbench/durations.json
data/cgbench/videos_3fps_480_noaudio/<video_uid>.mp4
```

### Step 1: Localization (and Single-Pass Inference)

Use `--revision combined` to enable **both localization routes**. The standard inference command writes a single answer per question. To reproduce the two-order QA scores, collect both probability vectors on the same decoded frames with `revision.answer_orders.collect`. Save the question ID and the returned vectors in each JSONL record, then run `revision.single_symmetric`. The collector already maps the reversed pass back to the original choice order.

Keep different runs in separate output directories and use the same checkpoint for Grounder and Verifier (with `--auto_planning` and `--auto_rephrasing` disabled):

```bash
export PYTHONPATH="./:$PYTHONPATH"

# Enable both localization routes (explicit time-cue refinement + question-gated visual grounding)
python -m videomind.eval.infer_auto \
    --revision combined \
    --dataset cgbench \
    --split test \
    --model_gnd_path model_zoo/VideoMind-2B \
    --model_ver_path model_zoo/VideoMind-2B \
    --pred_path outputs/combined-2b

# Visual-grounding-only ablation (no explicit time-cue route)
python -m videomind.eval.infer_auto \
    --revision visual \
    --dataset videomme \
    --split test \
    --model_gnd_path model_zoo/VideoMind-2B \
    --model_ver_path model_zoo/VideoMind-2B \
    --pred_path outputs/videomme-visual-2b
```

### Step 2: Two-Order Collection & Step 3: Scoring

Use [`revision/two_order_example.py`](revision/two_order_example.py) to bridge `output.json` from Step 1 to aligned two-order JSONL records (adding `id` alongside `a_probs` and `reversal_mapped_probs` from `revision.answer_orders.collect`) and score them with `revision.single_symmetric`:

```bash
# Self-contained verification demo (one 4-choice and one 5-choice example; no GPU required)
python -m revision.two_order_example --demo

# End-to-end GPU bridge from infer_auto.py output.json to two-order JSONL and answers
python -m revision.two_order_example \
    --pred_json outputs/combined-2b/output.json \
    --dataset cgbench \
    --model_path model_zoo/VideoMind-2B \
    --out_jsonl outputs/combined-2b/two_order_probs.jsonl \
    --answers_jsonl outputs/combined-2b/two_order_answers.jsonl

# Score an existing aligned two-order JSONL file directly
python -m revision.single_symmetric outputs/combined-2b/two_order_probs.jsonl --expected 3000 > answers.jsonl

# Run unit tests for all revision decision rules and the 4-choice / 5-choice bridge
python -m unittest revision.test_revision
```

### Running Original Agreement-Based Inference

The earlier agreement-based mode remains available as `--revision original`:

```bash
# Inspect commands without GPU/models
CUDA_VISIBLE_DEVICES=0 bash scripts/evaluation/eval_auto_2b.sh cgbench test cgbench_original_2b --dry-run

# Single-GPU or Multi-GPU execution (specify a fresh output directory name)
CUDA_VISIBLE_DEVICES=0,1,2,3 bash scripts/evaluation/eval_auto_2b.sh cgbench test cgbench_original_2b
```

Key arguments for `videomind/eval/infer_auto.py`:

| Argument | Description |
| :--- | :--- |
| `--revision` | Inference mode: `original` (legacy), `visual` (visual grounding only), or `combined` (both localization routes) |
| `--model_gnd_path` | Path to the Grounder checkpoint (required) |
| `--model_ver_path` | Path to the Verifier checkpoint |
| `--model_pla_path` | Path to the Planner checkpoint (`original` mode only) |
| `--model_ans_path` | Optional dedicated Answerer adapter path (unused by released VideoMind checkpoints, which disable adapters during answering) |
| `--auto_rephrasing` | Enable planner-based query rephrasing (`original` mode only) |
| `--auto_planning` | Enable planner routing (`original` mode only) |
| `--use_subtitle` | Load subtitles if available for answering |
| `--chunk` / `--index` | Enable multi-GPU distributed inference |

---

## 🔮 Evaluation

### Single-Pass Localization and Answering Check

After Step 1 (`infer_auto.py`), compute localization metrics (`mIoU`, `R`) and single-pass answer accuracy:

```bash
PYTHONPATH=. python videomind/eval/eval_auto.py outputs/combined-2b --dataset cgbench
```

### Two-Order Answer Scoring

Once aligned two-order probability JSONL records have been collected with `revision.answer_orders.collect` (see Step 2 above), score them with:

```bash
python -m revision.single_symmetric outputs/combined-2b/two_order_probs.jsonl --expected 3000 > answers.jsonl
```

### Paired Localization Replay

For paired localization replay on retained visual predictions (the 2,882 non-timestamped CG-Bench questions):

```bash
python revision/replay.py ordinary.json
```

---

## 🔧 Training

ActiveLook is training-free at inference time and inherits VideoMind's training pipeline for optional backbone/adapter fine-tuning. See `scripts/finetune/` and `scripts/pretrain/` for details. Training supports:

- **DeepSpeed ZeRO 2/3** (configs in `scripts/zero*.json`)
- **BF16** mixed precision
- **LoRA** for parameter-efficient training
- **Multi-node** distributed training

---

## 📖 Citation

If you find this work helpful, please cite our paper:

```bibtex
@article{dang2025activelook,
  title={ActiveLook: Feedback-Driven Multi-Scale Active Perception for Long Video Reasoning},
  author={Dang, Jisheng and Chai, Mingxuan and Xu, Yipeng and Wan, Quan and Wang, Bimei and Peng, Hong and Hu, Bin and Tian, Qi and Chua, Tat-Seng},
  journal={IEEE Transactions on Multimedia},
  year={2025}
}
```

We also build upon [VideoMind](https://github.com/yeliudev/VideoMind). Please consider citing the original work:

```bibtex
@article{liu2025videomind,
  title={VideoMind: A Chain-of-LoRA Agent for Long Video Reasoning},
  author={Liu, Ye and Lin, Kevin Qinghong and Chen, Chang Wen and Shou, Mike Zheng},
  journal={arXiv preprint arXiv:2503.13444},
  year={2025}
}
```

---

## 📜 License

This project is released under the [BSD-3-Clause License](LICENSE). Parts of the code are adapted from [VideoMind](https://github.com/yeliudev/VideoMind), which is also released under the BSD-3-Clause License.
