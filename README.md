<h2 align="center">ActiveLook: Progressive Multi-Scale Active Perception for Long Video Reasoning</h2>

<p align="center">
  <a href="https://arxiv.org/"><img src="https://img.shields.io/badge/arXiv-Coming%20Soon-red"></a>
  <a href="https://github.com/xuan2915/ActiveLook"><img src="https://img.shields.io/badge/GitHub-ActiveLook-blue"></a>
  <img src="https://img.shields.io/badge/License-BSD--3--Clause-green">
  <img src="https://img.shields.io/badge/Under%20Review-orange">
</p>

> **TL;DR:** We reformulate long-video temporal grounding as a *query-guided progressive multi-scale inference framework* built on frozen VideoMind role adapters, deciding before decoding when to invoke a high-spatial view and reranking verified proposals by Verifier-weighted temporal support with no additional backbone training.

---

## 📌 Overview

**ActiveLook** is a training-free long-video reasoning framework built on top of [VideoMind](https://github.com/yeliudev/VideoMind) that addresses two core limitations in existing long-form video temporal grounding (TG) pipelines:

1. **Fixed single-scale visual input** — a single frame-sampling rate and spatial resolution cannot simultaneously capture brief transient actions and fine spatial details (such as text, signage, or clothing color), while running high-spatial sampling for every query adds visual computation even for motion-focused questions.
2. **Isolated verification scoring** — ranking candidate proposals by standalone semantic verification scores often favors overly wide spans mixed with unrelated frames over compact intervals of the target event.

ActiveLook introduces:

- 🎯 **Pre-Sampling Question-Dependent View Selection** — checks visual-detail terms in the question stem *before* video decoding, invoking the high-spatial view only on a match while skipping redundant high-resolution decoding and encoding otherwise.
- 🔬 **Progressive Multi-Scale Grounding & Unified Time-Cue Refinement** — combines complementary `standard`, `high_temporal`, and question-gated `high_spatial` views on the visual grounding route, and refines local frame-difference boundaries when a question specifies a valid explicit video timestamp.
- 🔀 **Cross-Scale Pooling & Temporal Support Reranking** — pools up to 10 proposals per executed view in sampling order, deduplicates overlapping spans, verifies shortlisted proposals, and reranks candidates by Verifier-weighted in-window coverage while preserving predicted Grounder boundaries.
- ⚡ **Training-Free Inference with Single-Question Two-Order Scoring** — reuses the frozen Qwen2-VL backbone and pretrained VideoMind role adapters (Grounder, Verifier, Answerer) with single-question symmetric two-order answer scoring across all four benchmarks.

<p align="center">
  <img width="800" src="assets/architecture.svg">
  <br>
  <i>Overview of the ActiveLook inference framework. ActiveLook first checks for a valid explicit video timestamp and refines local boundaries along the orange branch when present. On the visual grounding route, it runs the standard and high-temporal views and adds the high-spatial view (dashed path) when a visual-detail term matches the question stem. Shortlisted proposals are verified and reranked by temporal support, and both routes pass the selected evidence clip to the two-order Answerer.</i>
</p>

---

## 📊 Main Results

All reported scores below use the unified **single-question symmetric two-order answer scoring** protocol (`revision/single_symmetric.py`) and unified explicit time-cue routing (`--revision combined`) documented in [`docs/revision-evaluation.md`](docs/revision-evaluation.md). The single-pass `response` field from `infer_auto.py` alone does not reproduce the two-order answer accuracies.

| Model | CG-Bench mini (Long Acc. / mIoU / R / A) | Video-MME (2,700) | MLVU Dev M-Avg (2,174) | LVBench (1,549) |
| :--- | :---: | :---: | :---: | :---: |
| VideoMind-2B | 31.00 / 5.94 / 8.50 / 4.02 | 55.4 | 58.7 | 35.4 |
| **ActiveLook-2B** | **34.97 / 8.47 / 12.47 / 6.11** | **57.04** | **59.06** | **40.87** |
| VideoMind-7B | 38.40 / 7.10 / 9.93 / 4.67 | 58.2 | 64.4 | 40.8 |
| **ActiveLook-7B** | **40.90 / 10.34 / 14.95 / 7.93** | **63.93** | **64.80** | **46.16** |

> **Protocol Note:** Explicit time-cue parsing runs uniformly across all four benchmarks, matching **118** questions on CG-Bench mini, **6** on Video-MME, **0** on MLVU Dev, and **205** on LVBench; all remaining queries use visual grounding. On CG-Bench mini across all 3,000 questions, **visual grounding alone** reaches **34.10 / 7.21 / 10.58 / 5.24** (2B) and **40.20 / 9.09 / 13.03 / 7.01** (7B). Relative to fixed three-view sampling on visual-search queries, question-dependent view selection reduces requested Grounder views by **22.10%** on CG-Bench (2,882 visual queries), **30.23%** on Video-MME (2,694), **28.18%** on MLVU Dev (2,174), and **26.76%** on LVBench (1,344).

---

## 🆕 Key Innovation: Progressive Multi-Scale Active Perception

The inference pipeline is implemented across [`videomind/eval/infer_auto.py`](videomind/eval/infer_auto.py) and [`revision/`](revision/).

### Multi-Scale Grounding Views

| View | FPS | Max Frames | Pixel Area per Frame | Usage |
| :--- | ---: | ---: | :---: | :--- |
| `standard` | 1.0 | 150 | 36–64 × 28² px | Always active on visual route |
| `high_temporal` | 1.5 | 200 | 32–56 × 28² px | Always active on visual route |
| `high_spatial` | 0.8 | 120 | 48–80 × 28² px | On demand (`g(q) = 1`) |

- **Standard** balances frame rate and spatial resolution for global scene context.
- **High-temporal** trades per-frame pixel area for higher FPS and frame cap to recover brief actions and rapid transitions.
- **High-spatial** allocates more pixels per frame at a lower frame cap to resolve small objects, clothing colors, logos, and on-screen text.

### Question-Dependent View Selection

Implemented in [`revision/frozen.py`](revision/frozen.py). Across all four benchmarks, ActiveLook reads the lowercased question stem prior to answer options before decoding and checks whole-word matches against the same fixed lexicon of 18 visual-detail terms (`letter`, `letters`, `word`, `words`, `color`, `colour`, `text`, `written`, `screen`, `sign`, `read`, `shape`, `pattern`, `clothes`, `wearing`, `image`, `logo`, `number`). When no term matches (`g(q) = 0`), both frame decoding and Grounder inference for `high_spatial` are skipped.

### Cross-Scale Pooling & Temporal Support Reranking

1. Up to **10** proposals are collected per executed view in Table I order (`standard`, `high_temporal`, then `high_spatial` when active) and deduplicated at `tIoU > 0.90` keeping the higher Grounder score.
2. The **Verifier** evaluates at most the first **20** retained proposals in merged order with surrounding context (minimum 2 s duration extended by half on each side, clipped to $[0, T]$).
3. Candidate support windows of duration $w = \min\{T, 90, \max(32, 0.16T)\}$ seconds are aligned to each verified proposal's start, midpoint, and end with window starts constrained to $[0, T - w]$.
4. The final evidence interval maximizes $v_i + \sigma_v r_i(U^*)$ using one-sided in-window coverage $r_i(U^*) = |U^* \cap z_i| / \max\{|z_i|, 10^{-6}\}$, preserving its original Grounder boundaries.

### Explicit Temporal Cue Refinement

Implemented in [`revision/temporal.py`](revision/temporal.py). Under `--revision combined`, valid time mentions within $[0, T]$ in the question stem (excluding clocks, timers, game time, and scoreboards) initialize a power-of-two window at 3 fps (minimum 8 frames) and refine each boundary independently within half a radius via local RGB frame differences before passing the refined clip directly to the Answerer.

### Single-Question Two-Order Answer Scoring

Implemented in [`revision/answer_orders.py`](revision/answer_orders.py) and [`revision/single_symmetric.py`](revision/single_symmetric.py). The Answerer scores the same decoded evidence clip twice, presenting answer options in original and reversed orders, and maps both probability vectors back to original option indices. For each pass $k \in \{1, 2\}$, ActiveLook weights log scores $s_{k,j} = \log\max(p_{k,j}, 10^{-20})$ by probability concentration $c_k = \sum_j p_{k,j}^2 - 1/K$ divided by log-score spread $d_k = \max(\bar{s}_k - \min_j s_{k,j}, 10^{-9})$ to obtain a provisional answer $y^*$, followed by a rank check in the larger-spread pass (selecting its top choice if $d_1 \neq d_2$ and at least two options receive strictly higher probability than $y^*$). Each prediction depends only on the two aligned passes of the current question and is invariant to swapping the two aligned distributions. See [`docs/revision-evaluation.md`](docs/revision-evaluation.md) for rule selection details and legacy version notes.

---

## 🏗️ Repository Structure

```
ActiveLook/
├── assets/
│   └── architecture.svg       # Vector architecture diagram
├── docs/
│   └── revision-evaluation.md # Full reproduction guide, protocol, metrics & version history
├── revision/
│   ├── frozen.py              # ⭐ Question gate & temporal support reranking
│   ├── temporal.py            # ⭐ Explicit timestamp parsing & frame-difference refinement
│   ├── answer_orders.py       # ⭐ Two-order Answerer probability collection
│   ├── single_symmetric.py    # ⭐ Current (R40) single-question symmetric two-order scorer
│   ├── uniform.py             # Legacy (pre-R40) cross-video leave-one-video-out scorer
│   ├── replay.py              # Paired localization replay on retained visual outputs
│   └── test_revision.py       # Unit tests for all revision decision rules
├── videomind/
│   ├── constants.py           # Role prompts (Planner, Grounder, Verifier, Answerer)
│   ├── conversation.py        # Conversation utilities
│   ├── dataset/               # Dataset loaders and preprocessors
│   ├── eval/
│   │   ├── infer_auto.py      # ⭐ Core: Original, visual, and combined multi-scale inference
│   │   ├── eval_auto.py       # Evaluation metric computation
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
- Python ≥ 3.10
- CUDA ≥ 11.8 (NVIDIA GPU) or supported Ascend NPU
- PyTorch ≥ 2.0 (PyAV (`pip install av`) is required for `--revision combined` 3 fps timestamp edge refinement)

### Install

```bash
git clone https://github.com/xuan2915/ActiveLook.git
cd ActiveLook
pip install -r requirements.txt
# Required for --revision combined (3 fps local frame-difference boundary refinement)
pip install av
```

---

## 🚀 Quick Start

### Model & Data Preparation

Download the pretrained VideoMind weights:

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

### Running Revised Inference

Use `--revision combined` for the full unified pipeline across all four benchmarks (`cgbench`, `videomme`, `mlvu`, `lvbench`), and `--revision visual` for the visual-grounding-only ablation. Keep different runs in separate output directories and use the same checkpoint for Grounder and Verifier (with `--auto_planning` and `--auto_rephrasing` disabled).

```bash
export PYTHONPATH="./:$PYTHONPATH"

# Full ActiveLook inference (unified time-cue refinement + question-gated visual grounding)
python -m videomind.eval.infer_auto \
    --revision combined \
    --dataset cgbench \
    --split test \
    --model_gnd_path model_zoo/VideoMind-2B \
    --model_ver_path model_zoo/VideoMind-2B \
    --pred_path outputs/combined-2b

# Visual-grounding-only ablation (e.g., CG-Bench visual-only or Video-MME)
python -m videomind.eval.infer_auto \
    --revision visual \
    --dataset videomme \
    --split test \
    --model_gnd_path model_zoo/VideoMind-2B \
    --model_ver_path model_zoo/VideoMind-2B \
    --pred_path outputs/videomme-visual-2b

# Run unit tests for all revision decision rules (gate, time cues, reranking, symmetric scoring)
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
| `--revision` | Inference mode: `original` (legacy), `visual` (visual grounding only), or `combined` (full ActiveLook) |
| `--model_gnd_path` | Path to the Grounder model (required) |
| `--model_ver_path` | Path to the Verifier model |
| `--model_pla_path` | Path to the Planner model (`original` mode only) |
| `--model_ans_path` | Path to a dedicated Answerer model (optional) |
| `--auto_rephrasing` | Enable planner-based query rephrasing (`original` mode only) |
| `--auto_planning` | Enable planner routing (`original` mode only) |
| `--use_subtitle` | Load subtitles if available for answering |
| `--chunk` / `--index` | Enable multi-GPU distributed inference |

---

## 🔮 Evaluation

After inference, compute standard localization and single-pass metrics:

```bash
PYTHONPATH=. python videomind/eval/eval_auto.py outputs/combined-2b --dataset cgbench
```

To apply the current **single-question symmetric two-order scoring** (Section III-E) over a JSONL file collected via `revision.answer_orders.collect` (where `reversal_mapped_probs` is already aligned to the original option order; see [`docs/revision-evaluation.md`](docs/revision-evaluation.md) for schema details):

```bash
python -m revision.single_symmetric all_rows.jsonl --expected 3000 > answers.jsonl
```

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
