<h2 align="center">ActiveLook: Progressive Multi-Scale Active Perception for Long Video Reasoning</h2>

<p align="center">
  <a href="https://arxiv.org/"><img src="https://img.shields.io/badge/arXiv-Coming%20Soon-red"></a>
  <a href="https://github.com/xuan2915/ActiveLook"><img src="https://img.shields.io/badge/GitHub-ActiveLook-blue"></a>
  <img src="https://img.shields.io/badge/License-BSD--3--Clause-green">
  <img src="https://img.shields.io/badge/Under%20Review-orange">
</p>

> **TL;DR:** We reformulate long-video temporal grounding as a *query-guided progressive multi-scale perception process* on top of a pretrained Chain-of-LoRA agent, deciding before sampling when to acquire a high-resolution view and selecting temporal evidence through Verifier-weighted temporal support—with no additional backbone training.

---

## 📌 Overview

**ActiveLook** is a training-free long-video reasoning framework built on top of [VideoMind](https://github.com/yeliudev/VideoMind) that addresses two core limitations in existing long-form video temporal grounding (TG) pipelines:

1. **Fixed single-scale visual input** — a single frame-sampling rate and spatial resolution cannot simultaneously capture brief transient actions and fine-grained visual details (such as labels, text, or clothing color) in long videos.
2. **Unselective multi-view overhead & noisy candidate ranking** — uniformly running high-resolution passes for every query wastes computation, while ranking proposals by isolated scores alone ignores temporal consensus across complementary views.

ActiveLook introduces:

- 🎯 **Question-Gated View Selection** — evaluates visual-detail cues in the question stem *before* constructing visual inputs, activating the high-spatial view strictly on demand while skipping redundant high-resolution passes on action-oriented queries.
- 🔬 **Progressive Multi-Scale Grounding** — combines complementary `standard`, `high_temporal`, and question-gated `high_spatial` views (plus explicit-time boundary refinement on CG-Bench when valid video timestamps appear in the question).
- 🔀 **Cross-Scale Pooling & Temporal Support Reranking** — pools top proposals across executed views, deduplicates overlapping spans, verifies shortlisted clips, and selects the proposal best supported by a Verifier-weighted temporal consensus window while preserving its exact boundaries.
- ⚡ **Training-Free Chain-of-LoRA Efficiency** — reuses the frozen Qwen2-VL backbone and pretrained VideoMind role adapters (Grounder, Verifier, Answerer) with zero extra training, paired with two-order answer calibration across benchmarks.

<p align="center">
  <img width="800" src="assets/architecture.svg">
  <br>
  <i>Overview of the ActiveLook framework. In the visual path, ActiveLook runs the standard and high-temporal views and activates the high-spatial view (dashed arrows) when the question asks for fine visual details. The Verifier scores shortlisted proposals, and a weighted temporal support window guides the final selection. For valid video timestamps on CG-Bench, the time-assisted branch refines clip boundaries using local frame changes.</i>
</p>

---

## 📊 Main Results

All revised scores below use the unified **two-order answer scoring** protocol documented in [`docs/revision-evaluation.md`](docs/revision-evaluation.md). The single-pass `response` field from `infer_auto.py` alone does not reproduce these answer accuracies.

| Model | CG-Bench mini (Acc / mIoU / R / A) | Video-MME (2,700) | MLVU Dev M-Avg (2,174) | LVBench (1,549) |
| :--- | :---: | :---: | :---: | :---: |
| VideoMind-2B | 31.0 / 5.94 / 8.50 / 4.02 | 55.4 | 58.7 | 35.4 |
| **ActiveLook-2B** | **34.50 / 8.47 / 12.47 / 5.95** | **56.93** | **59.54** | **37.77** |
| VideoMind-7B | 38.4 / 7.10 / 9.93 / 4.67 | 58.2 | 64.4 | 40.8 |
| **ActiveLook-7B** | **40.73 / 10.34 / 14.95 / 7.60** | **63.93** | **64.54** | **43.12** |

> **Protocol Note:** The CG-Bench main result is **combined** (visual grounding on 2,882 questions + explicit-time localization on 118 timestamped questions), not a blind visual-only score. Without explicit-time cues, visual grounding alone achieves **7.21 mIoU** (2B) and **9.09 mIoU** (7B) across all 3,000 questions. Across 2,700 Video-MME questions, question-gated sampling reduces total views by **30.23%** (from 8,100 to 5,651) compared with fixed three-view sampling.

---

## 🆕 Key Innovation: Progressive Multi-Scale Active Perception

The revised inference pipeline is implemented across [`videomind/eval/infer_auto.py`](videomind/eval/infer_auto.py) and [`revision/`](revision/).

### Multi-Scale Grounding Views

| View | FPS | Max Frames | Pixel Area per Frame | Usage |
| :--- | ---: | ---: | :---: | :--- |
| `standard` | 1.0 | 150 | 36–64 × 28² px | Required |
| `high_temporal` | 1.5 | 200 | 32–56 × 28² px | Required |
| `high_spatial` | 0.8 | 120 | 48–80 × 28² px | On demand (`g(q) = 1`) |

- **Standard** provides global temporal coverage across the video.
- **High-temporal** increases frame rate and frame cap to capture short, transient actions.
- **High-spatial** allocates more pixels per frame and is triggered only when the question calls for fine visual details.

### Question-Gated View Selection

Implemented in [`revision/frozen.py`](revision/frozen.py). Before constructing visual inputs, ActiveLook checks whole-word visual-detail cues in the lowercased question stem before numbered options (`letter(s)`, `text`, `color`/`colour`, `wearing`, `written`, `word(s)`, `screen`, `sign`, `clothes`, `read`, `number`, `shape`, `image`, `logo`, `pattern`). This is a fixed lexical rule rather than a trained router; when no cue matches, both sampling and grounding for `high_spatial` are skipped.

### Cross-Scale Pooling & Temporal Support Reranking

1. Up to **10** top proposals are collected per executed view in sampling order and deduplicated at `tIoU > 0.90` (keeping the higher Grounder score).
2. The **Verifier** scores at most the first **20** retained intervals against the original question.
3. A support window of length $w = \min\{T, 90, \max(32, 0.16T)\}$ seconds is aligned to candidate start, center, or end points and scored by Verifier-weighted proposal coverage.
4. The final evidence clip maximizes $v_i + \sigma_v r_i(U^*)$ and retains its exact original boundaries.

### Explicit Time Cues (CG-Bench)

Implemented in [`revision/temporal.py`](revision/temporal.py). Under `--revision combined` on CG-Bench, valid absolute timestamps in the question stem (excluding `clock`, `timer`, `game time`, and `scoreboard`) initialize a power-of-two window at 3 fps (minimum 8 frames) and refine each boundary within half a radius using local RGB frame differences before passing the clip to the Answerer.

### Two-Order Answer Scoring

Implemented in [`revision/answer_orders.py`](revision/answer_orders.py) and [`revision/uniform.py`](revision/uniform.py). The Answerer scores the same decoded clip twice—in original and reversed option orders—followed by leave-one-video-out position/order log-probability centering and top-two probability-gap weighting across one complete benchmark run.

---

## 🏗️ Repository Structure

```
ActiveLook/
├── assets/
│   └── architecture.svg       # Vector architecture diagram
├── docs/
│   └── revision-evaluation.md # Evaluation protocol, metrics & release notes
├── revision/
│   ├── frozen.py              # ⭐ Question gate & temporal support reranking
│   ├── temporal.py            # ⭐ Explicit timestamp parsing & edge refinement
│   ├── answer_orders.py       # ⭐ Two-order Answerer probability collection
│   ├── uniform.py             # ⭐ Unified two-order calibration & prediction
│   ├── replay.py              # Paired localization replay on retained visual outputs
│   └── test_revision.py       # Unit tests for revision rules
├── videomind/
│   ├── constants.py           # Role prompts (Planner, Grounder, Verifier, Answerer)
│   ├── conversation.py        # Conversation utilities
│   ├── dataset/               # Dataset loaders and preprocessors
│   ├── eval/
│   │   ├── infer_auto.py      # ⭐ Core: Original & revised multi-scale inference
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
- PyTorch ≥ 2.0 (PyAV (`pip install av`) is additionally required for `--revision combined` on CG-Bench)

### Install

```bash
git clone https://github.com/xuan2915/ActiveLook.git
cd ActiveLook
pip install -r requirements.txt
# Required only for --revision combined (CG-Bench 3 fps timestamp edge refinement)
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

Use `--revision combined` for CG-Bench and `--revision visual` for the visual ablation as well as `videomme`, `mlvu`, and `lvbench`. Keep different runs in separate output directories and use the same checkpoint for Grounder and Verifier. Note that these modes port the archived revision decision rules into the public runner; independent end-to-end GPU parity against the archived distributed jobs remains to be checked.

```bash
export PYTHONPATH="./:$PYTHONPATH"

# CG-Bench combined mode (visual grounding + explicit time cues)
python -m videomind.eval.infer_auto \
    --revision combined \
    --dataset cgbench \
    --split test \
    --model_gnd_path model_zoo/VideoMind-2B \
    --model_ver_path model_zoo/VideoMind-2B \
    --pred_path outputs/combined-2b

# Visual-only mode (for CG-Bench ablation, videomme, mlvu, lvbench)
python -m videomind.eval.infer_auto \
    --revision visual \
    --dataset videomme \
    --split test \
    --model_gnd_path model_zoo/VideoMind-2B \
    --model_ver_path model_zoo/VideoMind-2B \
    --pred_path outputs/videomme-visual-2b

# Run unit tests for the revision decision rules
python -m unittest revision.test_revision
```

### Running Original Agreement-Based Inference

The legacy agreement-based mode remains the default (`--revision original`) for reproducing the earlier baseline:

```bash
# Inspect commands without GPU/models
CUDA_VISIBLE_DEVICES=0 bash scripts/evaluation/eval_auto_2b.sh cgbench test cgbench_original_2b --dry-run

# Single-GPU or Multi-GPU execution (specify a fresh output directory name)
CUDA_VISIBLE_DEVICES=0,1,2,3 bash scripts/evaluation/eval_auto_2b.sh cgbench test cgbench_original_2b
```

Key arguments for `videomind/eval/infer_auto.py`:

| Argument | Description |
| :--- | :--- |
| `--revision` | Inference mode: `original` (default), `visual`, or `combined` (CG-Bench only) |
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

After inference, compute standard benchmark metrics:

```bash
PYTHONPATH=. python videomind/eval/eval_auto.py outputs/combined-2b --dataset cgbench
```

To apply the unified **two-order answer scoring** over a merged JSONL file collected via `revision.answer_orders.collect` for one complete benchmark and model (see [`docs/revision-evaluation.md`](docs/revision-evaluation.md) for schema details):

```bash
python -m revision.uniform all_rows.jsonl > answers.jsonl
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
