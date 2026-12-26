"""End-to-end bridge from selected intervals to two-order JSONL and final answers.

Demonstrates how to turn localization outputs (``infer_auto.py`` ``output.json``)
into two-order probability records via ``revision.answer_orders.collect`` and
score them with ``revision.single_symmetric``.

Run the self-contained verification demo (one 4-choice and one 5-choice item,
no GPU or video files required):

    python -m revision.two_order_example --demo

Run on a real ``infer_auto.py`` localization output file with a GPU checkpoint:

    python -m revision.two_order_example \\
        --pred_json outputs/combined-2b/output.json \\
        --dataset cgbench \\
        --model_path model_zoo/VideoMind-2B \\
        --out_jsonl outputs/combined-2b/two_order_probs.jsonl \\
        --answers_jsonl outputs/combined-2b/two_order_answers.jsonl
"""

import argparse
import json
import math
from pathlib import Path

from revision import answer_orders, single_symmetric


def build_record(model, processor, qid, question, options, descriptor, frames, seed):
    """Collect aligned two-order probabilities for one question and attach its ID.

    ``revision.answer_orders.collect`` already maps the reversed pass back into
    the original option order; callers must not reverse ``reversal_mapped_probs``
    a second time.
    """
    collected = answer_orders.collect(
        model=model,
        processor=processor,
        question=question,
        options=options,
        descriptor=descriptor,
        frames=frames,
        seed=seed,
    )
    a_probs = collected["a_probs"]
    rev_mapped = collected["reversal_mapped_probs"]
    if len(a_probs) != len(options) or len(rev_mapped) != len(options):
        raise ValueError(f"Option count mismatch for id={qid}")
    if not (math.isclose(sum(a_probs), 1.0, rel_tol=1e-4, abs_tol=1e-4) and math.isclose(sum(rev_mapped), 1.0, rel_tol=1e-4, abs_tol=1e-4)):
        raise ValueError(f"Probabilities must sum to 1 for id={qid}")
    return {
        "id": qid,
        "a_probs": a_probs,
        "reversal_mapped_probs": rev_mapped,
    }


def collect_from_localization(pred_json, dataset_name, model_path, out_jsonl, answers_jsonl=None, device="cuda", num_threads=1):
    """Bridge ``infer_auto.py`` ``output.json`` -> two-order JSONL -> final answers."""
    from videomind.dataset.hybrid import DATASETS
    from videomind.dataset.utils import process_vision_info
    from videomind.model.builder import build_model
    from videomind.utils.parser import parse_span

    rows = json.loads(Path(pred_json).read_text(encoding="utf-8"))
    dataset_cls = DATASETS.get(dataset_name)
    min_pixels = getattr(dataset_cls, "MIN_PIXELS", 128) * 28 * 28
    max_pixels = getattr(dataset_cls, "MAX_PIXELS", 256) * 28 * 28
    max_frames = getattr(dataset_cls, "MAX_FRAMES", 32)
    fps = getattr(dataset_cls, "FPS", 2.0)

    model, processor = build_model(model_path, device=device)

    records = []
    out_path = Path(out_jsonl)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as fout:
        for idx, item in enumerate(rows):
            qid = item.get("sample_index", item.get("id", idx))
            duration = float(item["duration"])
            selected = item["pred"][0] if item.get("pred") else [0.0, duration]
            if hasattr(dataset_cls, "MIN_RATIO"):
                min_len = duration * dataset_cls.MIN_RATIO
            else:
                min_len = getattr(dataset_cls, "MIN_LEN", 32)
            s, e = parse_span(selected, duration, min_len)

            descriptor = {
                "type": "video",
                "video": item["video_path"],
                "num_threads": num_threads,
                "video_start": float(s),
                "video_end": float(e),
                "min_pixels": min_pixels,
                "max_pixels": max_pixels,
                "max_frames": max_frames,
                "fps": fps,
            }
            _, videos = process_vision_info([{"role": "user", "content": [descriptor]}])
            frames = videos[0]

            rec = build_record(
                model=model,
                processor=processor,
                qid=qid,
                question=item["question"],
                options=item["options"],
                descriptor=descriptor,
                frames=frames,
                seed=42 + int(qid) if isinstance(qid, int) else 42 + idx,
            )
            fout.write(json.dumps(rec) + "\n")
            records.append(rec)

    answers = [{"id": r["id"], "answer": single_symmetric.predict_row(r)} for r in records]
    if answers_jsonl:
        ans_path = Path(answers_jsonl)
        ans_path.parent.mkdir(parents=True, exist_ok=True)
        with ans_path.open("w", encoding="utf-8") as fans:
            for a in answers:
                fans.write(json.dumps(a) + "\n")
    return records, answers


def run_demo():
    """Verify the full collect -> JSONL -> single_symmetric pipeline on 4- and 5-choice items."""
    from contextlib import contextmanager
    import torch

    class _DemoTokenizer:
        def __init__(self):
            self._vocab = {"<pad>": 0}
            for ch in "ABCDE":
                self._vocab[ch] = len(self._vocab)
                self._vocab[" " + ch] = len(self._vocab)
            self._inv = {v: k for k, v in self._vocab.items()}

        def encode(self, text, add_special_tokens=False):
            if text in self._vocab:
                return [self._vocab[text]]
            if text.endswith("Best Option: ("):
                return [100, 101]
            for suf in list(self._vocab.keys()):
                if suf != "<pad>" and text.endswith("Best Option: (" + suf):
                    return [100, 101, self._vocab[suf]]
            return [100]

        def decode(self, ids):
            return "".join(self._inv.get(int(i), "") for i in ids)

    class _DemoProcessor:
        def __init__(self):
            self.tokenizer = _DemoTokenizer()

        def apply_chat_template(self, messages, add_generation_prompt=True):
            return messages[0]["content"][1]["text"] + "\n"

        def __call__(self, text, images=None, videos=None, return_tensors="pt"):
            class _Batch(dict):
                def to(self, dev):
                    return self

            return _Batch(
                prompt_text=text[0],
                input_ids=torch.tensor([[100, 101]], dtype=torch.long),
                video_grid_thw=torch.tensor([[4, 8, 8]], dtype=torch.long),
            )

    class _DemoModel:
        def __init__(self, target_keyword):
            self._param = torch.zeros(1)
            self._target = target_keyword.lower()
            self.adapter_disabled_calls = 0

        def parameters(self):
            yield self._param

        @contextmanager
        def disable_adapter(self):
            self.adapter_disabled_calls += 1
            yield

        def generate(self, prompt_text, **kwargs):
            # Score whichever displayed option letter matches the target keyword highest.
            lines = [ln for ln in prompt_text.splitlines() if ln.startswith("(") and ") " in ln]
            logits = torch.full((1, 20), -4.0)
            for idx, ln in enumerate(lines):
                letter = chr(65 + idx)
                code = 1 + 2 * idx  # matches _DemoTokenizer
                logits[0, code] = 2.5 if self._target in ln.lower() else 0.2 - 0.05 * idx
            top_id = int(logits[0].argmax())

            class _Out:
                scores = [logits]
                sequences = torch.tensor([[100, 101, top_id]], dtype=torch.long)

            return _Out()

    orig_sync = torch.cuda.synchronize
    torch.cuda.synchronize = lambda *a, **kw: None
    try:
        samples = [
            {
                "id": "demo_4choice",
                "question": "What color is the mug on the table?",
                "options": ["Red mug", "Blue mug", "Green mug", "Yellow mug"],
                "target": "blue",
                "expected_answer": "B",
                "seed": 101,
            },
            {
                "id": "demo_5choice",
                "question": "Which object does the speaker pick up at 1:39?",
                "options": ["Notebook", "Microphone", "Coffee cup", "Remote control", "Keychain"],
                "target": "remote",
                "expected_answer": "D",
                "seed": 102,
            },
        ]

        processor = _DemoProcessor()
        results = []
        for s in samples:
            model = _DemoModel(s["target"])
            descriptor = {"type": "video", "video": "demo.mp4", "video_start": 0.0, "video_end": 10.0}
            frames = torch.zeros((4, 3, 28, 28))
            rec = build_record(
                model=model,
                processor=processor,
                qid=s["id"],
                question=s["question"],
                options=s["options"],
                descriptor=descriptor,
                frames=frames,
                seed=s["seed"],
            )
            assert model.adapter_disabled_calls == 2
            assert len(rec["a_probs"]) == len(s["options"])
            assert len(rec["reversal_mapped_probs"]) == len(s["options"])
            assert math.isclose(sum(rec["a_probs"]), 1.0, abs_tol=1e-5)
            assert math.isclose(sum(rec["reversal_mapped_probs"]), 1.0, abs_tol=1e-5)
            # Reversed pass mapped back once must agree on the original target option index.
            orig_top = max(range(len(s["options"])), key=lambda i: rec["a_probs"][i])
            rev_top = max(range(len(s["options"])), key=lambda i: rec["reversal_mapped_probs"][i])
            assert orig_top == rev_top
            ans = single_symmetric.predict_row(rec)
            assert ans == s["expected_answer"], f"Expected {s['expected_answer']}, got {ans}"
            results.append({"record": rec, "answer": ans})
        return results
    finally:
        torch.cuda.synchronize = orig_sync


def main(argv=None):
    parser = argparse.ArgumentParser(description="Two-order collection and scoring bridge.")
    parser.add_argument("--demo", action="store_true", help="Run self-contained 4-choice and 5-choice verification demo.")
    parser.add_argument("--pred_json", help="Path to infer_auto.py output.json.")
    parser.add_argument("--dataset", default="cgbench", choices=["cgbench", "videomme", "mlvu", "lvbench"])
    parser.add_argument("--model_path", help="Path to pretrained VideoMind checkpoint (2B or 7B).")
    parser.add_argument("--out_jsonl", help="Output path for aligned two-order probability JSONL.")
    parser.add_argument("--answers_jsonl", help="Optional output path for scored answer JSONL.")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--num_threads", type=int, default=1)
    args = parser.parse_args(argv)

    if args.demo:
        results = run_demo()
        for item in results:
            rec = item["record"]
            print(json.dumps({
                "id": rec["id"],
                "num_options": len(rec["a_probs"]),
                "sum_a_probs": round(sum(rec["a_probs"]), 6),
                "sum_reversal_mapped_probs": round(sum(rec["reversal_mapped_probs"]), 6),
                "a_probs": [round(x, 4) for x in rec["a_probs"]],
                "reversal_mapped_probs": [round(x, 4) for x in rec["reversal_mapped_probs"]],
                "answer": item["answer"],
            }))
        return

    if not (args.pred_json and args.model_path and args.out_jsonl):
        parser.error("Provide --demo or all of --pred_json, --model_path, and --out_jsonl.")

    collect_from_localization(
        pred_json=args.pred_json,
        dataset_name=args.dataset,
        model_path=args.model_path,
        out_jsonl=args.out_jsonl,
        answers_jsonl=args.answers_jsonl,
        device=args.device,
        num_threads=args.num_threads,
    )


if __name__ == "__main__":
    main()
