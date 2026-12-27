# ActiveLook Evaluation & Reproduction Guide

This document specifies the exact evaluation protocol, scoring rule, verified reference numbers, and version boundaries for the IEEE Transactions on Multimedia manuscript (`ActiveLook`).

---

## 1. Inference Modes & Version Boundaries

| Mode / Entry Point | Acquisition | Evidence Selection | Answer Scoring | Status / Use |
| :--- | :--- | :--- | :--- | :--- |
| `--revision combined` + `revision.answer_orders` + `revision.single_symmetric` | Both localization routes across all 4 benchmarks: explicit time-cue refinement (`revision/temporal.py`), otherwise `standard` + `high_temporal` + question-gated `high_spatial` (`revision/frozen.py`) | Sequential deduplication (`tIoU > 0.90`), Verifier on first 20 proposals, temporal support reranking | Single-question symmetric two-order scoring + rank check (`revision/single_symmetric.py`) | **Current paper main results** |
| `--revision visual` + `revision.answer_orders` + `revision.single_symmetric` | Visual grounding route only on all queries (no explicit time-cue routing) | Same cross-scale pooling & temporal support reranking | Same single-question scoring (`revision/single_symmetric.py`) | Visual-only ablation |
| `--revision original` (`scripts/evaluation/eval_auto_2b.sh`) | Agreement-based early stopping (`tIoU > 0.95`, \|c\_s − c\_t\| < 0.01) | Deduplication + standalone Verifier ranking | Single-pass Answerer | Legacy baseline (commit [`bf73c46`](https://github.com/xuan2915/ActiveLook/commit/bf73c465ef404348d49f9ba091cb4ff01c0827d4)) |
| `revision.uniform` | N/A (post-grounding scorer only) | N/A | Legacy cross-video calibration scorer | **Legacy archive only** — do not mix with current results |

---

## 2. Benchmark Protocol, Model Context & Localization Routes

All eight main evaluations (2B and 7B across four benchmarks) disable `--auto_planning` and `--auto_rephrasing` and run under the same software environment (Python 3.10, PyTorch 2.5.1, CUDA 12.4, Transformers 4.45.2, PEFT 0.14.0, PyAV 17.1.0):

- **Model roles and adapters:** ActiveLook uses the frozen VideoMind Grounder and Verifier adapters for visual localization. Released VideoMind-2B and VideoMind-7B checkpoints contain `grounder`, `verifier`, and `planner` adapters with no separate `answerer` adapter, so the shared Qwen2-VL backbone scores the answer choices with adapters disabled (`model.disable_adapter()` in both `revision/answer_orders.py` and `videomind/eval/infer_auto.py`).
- **Answerer frame limits and answering windows:** VideoMind defaults — `300` frames on Video-MME (with the answering window expanded to span at least `80%` of the video duration on both localization routes, matching `videomme.py: MIN_RATIO = 0.8`), and `32` frames on CG-Bench mini, MLVU Dev, and LVBench (where short evidence intervals are expanded to a minimum of `32` seconds subject to video duration via `parse_span`, while localization metrics are evaluated on the unexpanded interval $z^*$).
- **Explicit temporal cue refinement (`revision/temporal.py`):** Before visual sampling, ActiveLook parses the question stem for valid time mentions within `[0, T]`. The parser skips timestamp matching when the question contains the terms “clock”, “timer”, “game time”, or “scoreboard”. For matched cues, we convert the cue duration to a nominal frame count at 3 fps to set the initial window width (minimum 8 frames, rounded up to a power of two). We then compute RGB differences between consecutive decoded frames near the cue resized to 64 × 36 pixels to refine each boundary (Eq. 5).
  - Matched query counts across the four benchmarks: **CG-Bench mini: `118 / 3,000`**, **Video-MME: `6 / 2,700`**, **MLVU Dev: `0 / 2,174`**, **LVBench: `205 / 1,549`**.
- **Question-dependent view selection (`revision/frozen.py`):** On the remaining visual-grounding queries, all four benchmarks share the same fixed 18-term visual-detail lexicon (`letter`, `letters`, `word`, `words`, `color`, `colour`, `text`, `written`, `screen`, `sign`, `read`, `shape`, `pattern`, `clothes`, `wearing`, `image`, `logo`, `number`). Relative to fixed three-view sampling on visual queries:
  - CG-Bench mini (`2,882` visual queries): `971` high-spatial requests (`8,646 -> 6,735`, **-22.10%**)
  - Video-MME (`2,694` visual queries): `251` high-spatial requests (`8,082 -> 5,639`, **-30.23%**)
  - MLVU Dev (`2,174` visual queries): `336` high-spatial requests (`6,522 -> 4,684`, **-28.18%**)
  - LVBench (`1,344` visual queries): `265` high-spatial requests (`4,032 -> 2,953`, **-26.76%**)
- **MLVU Dev metric and release note:** The VideoMind four-choice MLVU Dev release contains `2,174` questions across `1,242` videos. Table V reports the official seven-task equal-weighted macro average (**M-Avg**); pooled accuracy across all `2,174` questions (`60.95%` at 2B, `66.56%` at 7B) is a separate metric.

---

## 3. Answer scoring

### Data Collection Bridge & Input Schema
Standard `infer_auto.py` localization outputs write a single answer per question (`output.json`). To reproduce two-order QA scores from selected intervals:

1. Decode the selected clip once per question using the dataset Answerer parameters (`parse_span` and `process_vision_info`).
2. Call `revision.answer_orders.collect(model, processor, question, options, descriptor, frames, seed)`, which evaluates the backbone with adapters disabled in original and reversed option orders and returns `{"a_probs": ..., "reversal_mapped_probs": ...}`.
3. Attach the question `"id"` and save one JSON object per line, then score the JSONL file with `revision.single_symmetric`.

- **Coordinate convention:** `collect` already maps the reversed pass back into the original option order (`reversal_mapped_probs = out[1][::-1]`). **Do not reverse `reversal_mapped_probs` again** before scoring.
- **Runnable bridge & self-check:** [`revision/two_order_example.py`](../revision/two_order_example.py) implements the full bridge from `output.json` to aligned JSONL and final answer letters, and includes a `--demo` self-check covering one 4-choice and one 5-choice item:

```bash
# Verify 4-choice and 5-choice collection -> JSONL -> scoring without GPU
python -m revision.two_order_example --demo

# Collect two-order JSONL and final answers from infer_auto.py output.json
python -m revision.two_order_example \
    --pred_json outputs/combined-2b/output.json \
    --dataset cgbench \
    --model_path model_zoo/VideoMind-2B \
    --out_jsonl outputs/combined-2b/two_order_probs.jsonl \
    --answers_jsonl outputs/combined-2b/two_order_answers.jsonl

# Score an existing aligned JSONL file directly
python -m revision.single_symmetric outputs/combined-2b/two_order_probs.jsonl --expected 3000 > answers.jsonl
```

- **Two-order Answerer compute budget:** Across all 3,000 CG-Bench mini questions, the two Answerer passes together averaged `3.53 s/query` at 2B and `3.26 s/query` at 7B excluding video decoding.

### Mathematical Rule
For one $K$-choice question with aligned probability vectors $p_1, p_2$ from the original and reversed passes:

1. Compute log scores $s_{k,j} = \log\max(p_{k,j}, 10^{-20})$, log-score spread $d_k = \max(\bar{s}_k - \min_j s_{k,j}, 10^{-9})$, and probability concentration $c_k = \sum_{j=1}^{K} p_{k,j}^2 - 1/K$.
2. Compute provisional winner $y^* = \arg\max_j \sum_{k \in \{1,2\}} (c_k / d_k) s_{k,j}$ (Eq. 6).
3. **Final rank check:** If $d_1 \neq d_2$ and the pass with the larger spread assigns strictly higher probability to at least two options than to $y^*$, return that pass's top-ranked option; if $d_1 = d_2$, retain $y^*$.
4. **Exchange symmetry:** Swapping $(p_1, p_2)$ leaves the final prediction unchanged (`revision.single_symmetric` asserts this on every scored row).

### Evaluation protocol
Results from all four benchmarks at both model sizes informed the choice of a shared scoring rule. Section III-E describes the rule implemented in `revision/single_symmetric.py`. At inference, each prediction uses only the two aligned option probability vectors for the current question.

Answer scoring affects QA accuracy and joint success. The selected intervals determine mIoU and grounding recall.

---

## 4. Verified Reference Tables (Reproducible with `revision/single_symmetric.py`)

### Table III — CG-Bench mini (3,000 questions)

| Method | Size | Long Acc. | mIoU | R | A |
| :--- | :---: | ---: | ---: | ---: | ---: |
| VideoMind (published) | 2B | 31.00 | 5.94 | 8.50 | 4.02 |
| **ActiveLook (Ours)** | **2B** | **34.97** | **8.47** | **12.47** | **6.11** |
| LongVA (published) | 7B | 28.70 | 2.94 | 3.86 | 1.78 |
| LLaVA-OV (published) | 7B | 31.10 | 1.63 | 1.78 | 1.08 |
| VideoMind (published) | 7B | 38.40 | 7.10 | 9.93 | 4.67 |
| **ActiveLook (Ours)** | **7B** | **40.90** | **10.34** | **14.95** | **7.93** |

*Visual-grounding-only ablation on all 3,000 CG-Bench questions (with `revision/single_symmetric.py`):* 2B `34.10 / 7.21 / 10.58 / 5.24`; 7B `40.20 / 9.09 / 13.03 / 7.01`.

### Table IV — CG-Bench mini Per-Threshold Hit Counts (3,000 questions)

| Model & Metric | tIoU ≥ 0.10 | tIoU ≥ 0.20 | tIoU ≥ 0.30 | tIoU ≥ 0.40 | tIoU ≥ 0.50 |
| :--- | ---: | ---: | ---: | ---: | ---: |
| ActiveLook-2B Grounding | 655 | 466 | 335 | 236 | 178 |
| ActiveLook-2B Joint | 317 | 239 | 163 | 114 | 84 |
| ActiveLook-7B Grounding | 794 | 537 | 401 | 296 | 214 |
| ActiveLook-7B Joint | 425 | 284 | 213 | 154 | **113** |

At `tIoU ≥ 0.50`, ActiveLook-2B joint hits split into `68` visual + `16` explicit-time (`84` total), and ActiveLook-7B joint hits split into `95` visual + `18` explicit-time (`113` total).

### Answer scores from Tables III and V

| Benchmark & Metric | VideoMind-2B | **ActiveLook-2B (Ours)** | VideoMind-7B | **ActiveLook-7B (Ours)** |
| :--- | ---: | ---: | ---: | ---: |
| CG-Bench mini (3,000) | 31.00 | **34.97** (1,049/3,000) | 38.40 | **40.90** (1,227/3,000) |
| Video-MME (2,700) | 55.4 | **57.04** (1,540/2,700) | 58.2 | **63.93** (1,726/2,700) |
| MLVU Dev M-Avg (2,174) | 58.7 | **59.06** (Pooled 60.95) | 64.4 | **64.80** (Pooled 66.56) |
| LVBench (1,549) | 35.4 | **40.87** (633/1,549) | 40.8 | **46.16** (715/1,549) |

### Effect of answer scoring

Both columns for each model use the same evidence clips. Single pass uses the original option order. Two orders combine the original and reversed orders after alignment. MLVU uses the mean of seven task accuracies. The other benchmarks use overall accuracy.

| Benchmark | 2B single pass | 2B two orders | 7B single pass | 7B two orders |
| :--- | ---: | ---: | ---: | ---: |
| CG-Bench mini | 33.53 | 34.97 | 39.70 | 40.90 |
| Video-MME | 56.48 | 57.04 | 62.52 | 63.93 |
| MLVU Dev | 58.50 | 59.06 | 63.33 | 64.80 |
| LVBench | 39.90 | 40.87 | 45.38 | 46.16 |

### Offline Candidate-Pool Replay Reference (2,882 Visual CG-Bench Questions, Table VII)

On retained verified proposal pools (`revision/replay.py` for 2B and official 7B visual shards):
- **2B mIoU:** Standard only `6.71`, High-temporal only `6.68`, Grounder score `4.86`, Verifier score `7.18`, **All selected views + Temporal support `7.42`**.
- **7B mIoU:** Standard only `8.09`, High-temporal only `8.13`, Grounder score `5.85`, Verifier score `8.91`, **All selected views + Temporal support `9.37`**.
- If a single-source restriction leaves no verified candidate for a question, the replay retains the clip selected from the full pool.

---

## 5. Version History (`revision/uniform.py`)

- **Current release:** Both localization routes across all four benchmarks together with single-question symmetric two-order answer scoring (`revision/single_symmetric.py`).
- **Legacy archive ([commit `ccc8479`](https://github.com/xuan2915/ActiveLook/commit/ccc8479)):** Earlier archival scripts are retained strictly for reference and must not be mixed with the current single-question probability caches or tables.
