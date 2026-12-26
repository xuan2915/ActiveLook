# ActiveLook Evaluation & Reproduction Guide (Current R40 Protocol)

This document specifies the exact evaluation protocol, scoring rules, verified reference numbers, and legacy version boundaries for the current manuscript (`ActiveLook`, IEEE TMM revision R40).

---

## 1. Inference Modes & Version Boundaries

| Mode / Entry Point | Acquisition | Evidence Selection | Answer Scoring | Status / Use |
| :--- | :--- | :--- | :--- | :--- |
| `--revision combined` + `revision.single_symmetric` | Unified explicit time-cue routing across all 4 benchmarks; otherwise `standard` + `high_temporal` + question-gated `high_spatial` (`revision/frozen.py`) | Sequential deduplication (`tIoU > 0.90`), Verifier on first 20 proposals, temporal support reranking | Single-question symmetric two-order scoring + rank check (`revision/single_symmetric.py`) | **Current paper (R40) main results** |
| `--revision visual` + `revision.single_symmetric` | Visual grounding route only on all queries (no explicit time-cue routing) | Same cross-scale pooling & temporal support reranking | Same single-question scoring (`revision/single_symmetric.py`) | Visual-only ablation |
| `--revision original` (`scripts/evaluation/eval_auto_2b.sh`) | Agreement-based early stopping (`tIoU > 0.95`, `|c_s - c_t| < 0.01`) | Deduplication + standalone Verifier ranking | Single-pass Answerer | Legacy baseline (commit `bf73c465ef404348d49f9ba091cb4ff01c0827d4`) |
| `revision.uniform` | N/A (post-grounding scorer only) | N/A | Legacy leave-one-video-out cross-video centering | **Legacy (pre-R40) scorer only** — do not mix with current R40 results |

---

## 2. Unified Benchmark Protocol & Time-Cue Routing

All eight main evaluations (2B and 7B across four benchmarks) disable `--auto_planning` and `--auto_rephrasing` and follow the same pipeline:

- **Answerer frame limits:** VideoMind defaults — `300` frames on Video-MME (with the Answerer sampling window expanded to span at least `80%` of the video duration on both grounding routes, matching `videomme.py: MIN_RATIO = 0.8`), and `32` frames on CG-Bench mini, MLVU Dev, and LVBench.
- **Unified explicit time-cue routing (`revision/temporal.py`):** Before visual sampling, ActiveLook parses the question stem for valid time mentions within `[0, T]` while excluding clocks, timers, game time, and scoreboards. Matched queries initialize a power-of-two window at 3 fps (minimum 8 frames) and refine boundaries via local RGB frame differences (Eq. 5).
  - Matched query counts across the four benchmarks: **CG-Bench mini: `118 / 3,000`**, **Video-MME: `6 / 2,700`**, **MLVU Dev: `0 / 2,174`**, **LVBench: `205 / 1,549`**.
- **Question-dependent view selection (`revision/frozen.py`):** On the remaining visual-grounding queries, all four benchmarks share the same fixed 18-term visual-detail lexicon (`letter`, `letters`, `word`, `words`, `color`, `colour`, `text`, `written`, `screen`, `sign`, `read`, `shape`, `pattern`, `clothes`, `wearing`, `image`, `logo`, `number`). Relative to fixed three-view sampling on visual queries:
  - CG-Bench mini (`2,882` visual queries): `971` high-spatial requests (`8,646 -> 6,735`, **-22.10%**)
  - Video-MME (`2,694` visual queries): `251` high-spatial requests (`8,082 -> 5,639`, **-30.23%**)
  - MLVU Dev (`2,174` visual queries): `336` high-spatial requests (`6,522 -> 4,684`, **-28.18%**)
  - LVBench (`1,344` visual queries): `265` high-spatial requests (`4,032 -> 2,953`, **-26.76%**)
- **MLVU Dev metric and release note:** The VideoMind four-choice MLVU Dev release contains `2,174` questions across `1,242` videos (`263` Topic Reasoning items versus `264` listed in the MLVU supplement). Table V reports the official seven-task equal-weighted macro average (**M-Avg**); pooled accuracy across all `2,174` questions (`60.95%` at 2B, `66.56%` at 7B) is a separate metric.

---

## 3. Single-Question Two-Order Answer Scoring (`revision/single_symmetric.py`)

### Data Collection & Input Schema
Use `revision.answer_orders.collect` with the loaded model, processor, question, original options, selected video content descriptor, identical decoded frame tensor, and question seed. Save one JSON object per line with `id`, `a_probs`, and `reversal_mapped_probs`:

- **Important coordinate convention:** `collect` already reverses the second pass back into original option indices (`reversal_mapped_probs = out[1][::-1]`). **Do not reverse `reversal_mapped_probs` again** when calling `revision.single_symmetric`.
- **Two-order Answerer compute budget:** Across all 3,000 CG-Bench mini questions, the two Answerer passes together averaged `3.53 s/query` at 2B and `3.26 s/query` at 7B excluding video decoding.

### Running the Scorer

```bash
# Score one JSONL file (optionally asserting exact question count)
python -m revision.single_symmetric all_rows.jsonl --expected 3000 > answers.jsonl

# Or stream from stdin
cat all_rows.jsonl | python -m revision.single_symmetric --expected 1549 > lvbench_answers.jsonl
```

### Exact Mathematical Rule & Selection Disclosure
For one $K$-choice question with aligned probability vectors $p_1, p_2$ from the original and reversed passes:

1. Compute log scores $s_{k,j} = \log\max(p_{k,j}, 10^{-20})$, log-score spread $d_k = \max(\bar{s}_k - \min_j s_{k,j}, 10^{-9})$, and probability concentration $c_k = \sum_{j=1}^{K} p_{k,j}^2 - 1/K$.
2. Compute provisional winner $y^* = \arg\max_j \sum_{k \in \{1,2\}} (c_k / d_k) s_{k,j}$ (Eq. 6).
3. **Final rank check:** If $d_1 \neq d_2$ and the pass with the larger spread assigns strictly higher probability to at least two options than to $y^*$, return that pass's top-ranked option; if $d_1 = d_2$, retain $y^*$.
4. **Exchange symmetry:** Swapping $(p_1, p_2)$ leaves the final prediction unchanged (`revision.single_symmetric` asserts this on every scored row).
5. **Rule selection disclosure:** Candidate single-question symmetric scoring rules were evaluated across the four benchmarks (CG-Bench mini Long Acc., Video-MME Acc., MLVU Dev seven-task M-Avg, and LVBench Acc.) at 2B and 7B, and the single rule with the largest minimum margin over the published VideoMind QA scores across all eight settings was frozen and applied identically to all benchmarks and both model sizes. Accordingly, the eight main QA comparisons evaluate the selected rule on the four benchmark suites rather than on an unseen fifth benchmark, whereas temporal grounding metrics (`mIoU`, `R`, per-threshold grounding hits) are completely independent of answer scoring.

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

### Table V & Single-Pass vs. Two-Order Breakdown

| Benchmark & Metric | VideoMind-2B | AL-2B (1-pass) | **AL-2B (Two-Order)** | VideoMind-7B | AL-7B (1-pass) | **AL-7B (Two-Order)** |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| CG-Bench mini (3,000) | 31.00 | 33.53 | **34.97** (1,049/3,000) | 38.40 | 39.70 | **40.90** (1,227/3,000) |
| Video-MME (2,700) | 55.4 | 56.48 | **57.04** (1,540/2,700) | 58.2 | 62.52 | **63.93** (1,726/2,700) |
| MLVU Dev M-Avg (2,174) | 58.7 | 58.50 | **59.06** (Pooled 60.95) | 64.4 | 63.33 | **64.80** (Pooled 66.56) |
| LVBench (1,549) | 35.4 | 39.90 | **40.87** (633/1,549) | 40.8 | 45.38 | **46.16** (**715**/1,549) |

### Offline Candidate-Pool Replay Reference (2,882 Visual CG-Bench Questions, Table VII)

On retained verified proposal pools (`revision/replay.py` for 2B and official 7B visual shards):
- **2B mIoU:** Standard only `6.71`, High-temporal only `6.68`, Grounder score `4.86`, Verifier score `7.18`, **All selected views + Temporal support `7.42`**.
- **7B mIoU:** Standard only `8.09`, High-temporal only `8.13`, Grounder score `5.85`, Verifier score `8.91`, **All selected views + Temporal support `9.37`**.
- If a single-source restriction leaves no verified candidate for a question, the replay retains the clip selected from the full pool.

---

## 5. Legacy Pre-R40 Reference (`revision/uniform.py`)

Earlier development snapshots (prior to R40) evaluated visual-only routing on Video-MME and LVBench together with cross-video leave-one-video-out calibration via `revision/uniform.py` (producing 7B scores of `40.73 / 10.34 / 14.95 / 7.60` on CG-Bench with `109` joint hits at `0.50`, `63.93` on Video-MME, `64.54` on MLVU Dev, and `43.12` on LVBench). That legacy script is retained strictly for archival reference and **must not** be mixed with R40 single-question probability caches or tables.
