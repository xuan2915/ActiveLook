# Revised evaluation: protocol and release checklist

The original public entry point is [eval_auto_2b.sh](../scripts/evaluation/eval_auto_2b.sh), based on source commit `bf73c465ef404348d49f9ba091cb4ff01c0827d4`. It is not the runner used to obtain the revised combined results.

| Condition | Acquisition | Evidence selection | Appropriate use |
| --- | --- | --- | --- |
| Original public runner | First two prescribed views, with agreement-based optional third view | Deduplication and Verifier ranking | Earlier baseline |
| Revised visual ablation | Standard and high-temporal views; optional high-spatial view before grounding by question-text cues | Deduplication, Verifier, window-guided candidate ranking | Main analysis of visual overlap without explicit-time substitution |
| Revised CG-Bench combined | Revised visual predictions on 2,882 questions; stored time-assisted predictions on 118 explicitly timed questions | Both interval and answer can differ in the subset | Combined benchmark result, not blind visual localization |

For CG-Bench mini, use all 3,000 questions. Report long-video answer accuracy, temporal mIoU, and recall and joint answer-plus-grounding success averaged over tIoU thresholds 0.10, 0.20, 0.30, 0.40 and 0.50. Both hit rates use the full set as denominator; also show them by threshold. Keep combined and visual-ablation outputs separately identifiable. For Video-MME, report the full 2,700 questions and the three duration bins. For MLVU, the VideoMind four-option development release has 2,174 questions. Use the unweighted mean of the seven task accuracies (M-Avg); pooled accuracy is a separate metric. For LVBench, report overall and task accuracy on the 1,549-question release.

## Revision modes

The decision rule in revision/frozen.py matches detail terms before grounding. Temporal cues in revision/temporal.py are parsed from the question alone. For CG-Bench the combined policy takes a valid absolute cue first. At 3 fps the extent is rounded up to a power of two with a minimum of eight frames. Boundary refinement scores local frame differences near each edge. The selected clip goes to the Answerer. All other queries follow the visual path. No benchmark IDs or target intervals are used for routing.

The project runs used separate retained responses for 118 time-cued questions. The public code implements the two branches in one entry point. Validate media, question ordering, gate calls, selected intervals and answers against the archived runs before claiming identical end-to-end reproduction. The offline comparison yields 6.7094, 6.6878, 4.8577, 7.1818 and 7.4232 mIoU for the standard source, temporal source, Grounder scores, Verifier scores and weighted selection respectively. Source restrictions preserve the final visual prediction if no candidate survives. These are selection comparisons on retained proposals.

## Two-order answer scoring

Use revision.answer_orders.collect with the loaded VideoMind model, processor, question, original options, the selected video content descriptor, the decoded frame tensor and the question seed. Save one JSON object per line with id, video and both probability vectors returned by collect. The video key must identify the whole video across all questions. Run both orders with identical frames. Each option combines the bare letter and space-prefixed letter logits. The reverse vector is stored in original letter order.

    python -m revision.uniform all_rows.jsonl > answers.jsonl

Merge all shards for one model and one benchmark before calibration. Group by option count. Center the log probabilities by position and order using questions from other videos. Weight by the top-two probability gap divided by the population standard deviation of log probabilities. Restore option order, add the scores, and use the original winner if at least two original options rank above the proposed answer. The rule was developed on MLVU Dev and CG-Bench samples. The same code scores all eight runs.

CG-Bench grounding counts from 0.1 to 0.5 are 655/466/335/236/178 and 794/537/401/296/214 for 2B and 7B. Joint counts are 310/230/158/111/84 and 405/272/206/148/109. The view selection and stopping ablations retain their original single answer pass.
