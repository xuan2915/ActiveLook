"""Single-question symmetric two-order answer scoring (Section III-E).

Both probability vectors MUST already be aligned to the original option order
(e.g., ``a_probs`` and ``reversal_mapped_probs`` from ``revision.answer_orders.collect``).
Do not reverse ``reversal_mapped_probs`` a second time.
"""

import argparse
import json
import sys
import numpy as np


def choose(first, second):
    """Select the 0-based option index for one question from two aligned passes."""
    p = np.asarray([first, second], dtype=np.float64)
    if p.ndim != 2 or p.shape[1] < 2 or not np.isfinite(p).all() or (p < 0).any() or not np.allclose(p.sum(1), 1.0):
        raise ValueError("Expected two normalized probability vectors of the same size")
    logits = np.log(np.maximum(p, 1e-20))
    spread = np.maximum(logits.mean(axis=1) - logits.min(axis=1), 1e-9)
    confidence = np.sum(p * p, axis=1) - 1.0 / p.shape[1]
    score = (logits * (confidence / spread)[:, None]).sum(axis=0)
    winner = int(score.argmax())
    if spread[0] == spread[1]:
        return winner
    anchor = p[spread.argmax()]
    return int(anchor.argmax()) if np.count_nonzero(anchor > anchor[winner]) >= 2 else winner


def predict_row(row):
    """Return the predicted answer letter (A, B, ...) for one JSON record."""
    first = row["a_probs"]
    second = row["reversal_mapped_probs"]
    idx = choose(first, second)
    if choose(second, first) != idx:
        raise ValueError(f"Exchange symmetry check failed for id={row.get('id')}")
    return chr(65 + idx)


def predict(rows):
    """Score a sequence of records independently, one question at a time."""
    return [predict_row(r) for r in rows]


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Single-question symmetric two-order answer scoring (Section III-E)."
    )
    parser.add_argument(
        "input_jsonl",
        nargs="?",
        default="-",
        help="Path to JSONL file containing aligned a_probs and reversal_mapped_probs, or '-' for stdin.",
    )
    parser.add_argument(
        "--expected",
        type=int,
        default=None,
        help="Optional expected question count for strict completeness verification.",
    )
    args = parser.parse_args(argv)

    stream = sys.stdin if args.input_jsonl == "-" else open(args.input_jsonl, encoding="utf-8")
    seen = set()
    try:
        for line in stream:
            if not line.strip():
                continue
            row = json.loads(line)
            qid = row["id"]
            if qid in seen:
                raise ValueError(f"Duplicate question ID: {qid}")
            seen.add(qid)
            ans = predict_row(row)
            print(json.dumps({"id": qid, "answer": ans}))
    finally:
        if stream is not sys.stdin:
            stream.close()

    if not seen:
        raise ValueError("Expected a nonempty JSONL input")
    if args.expected is not None and len(seen) != args.expected:
        raise ValueError(f"Unexpected row count: got {len(seen)}, expected {args.expected}")


if __name__ == "__main__":
    main()
