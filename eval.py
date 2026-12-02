from __future__ import annotations

import argparse
import asyncio
import json

from evaluator import EvaluationSpec, JsonlStore, Runner, read_records
from evaluator.business import ANSWERERS, JUDGES, FieldSpec, map_records


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="eval.py",
        description=(
            "Generic evaluation entry: load a dataset, run an answerer and a judge, "
            "and write JSONL results."
        ),
    )
    parser.add_argument("--dataset", required=True, help="path to a JSON or JSONL file")
    parser.add_argument("--question-field", default="question", help="field holding the question")
    parser.add_argument("--answer-field", default="answer", help="field holding the ground truth")
    parser.add_argument("--id-field", default=None, help="optional field holding the sample id")
    parser.add_argument(
        "--answerer", default="echo", choices=sorted(ANSWERERS), help="answerer to use"
    )
    parser.add_argument(
        "--judge", default="exact_match", choices=sorted(JUDGES), help="judge to use"
    )
    parser.add_argument("--output", default="runs/results.jsonl", help="output JSONL path")
    parser.add_argument("--run-id", default="run", help="run id (the result key)")
    parser.add_argument("--limit", type=int, default=None, help="only the first N samples")
    parser.add_argument("--trigger", required=True, help="trigger source, written to the spec")
    parser.add_argument("--purpose", default="", help="purpose of this evaluation")
    parser.add_argument("--note", default="", help="note")
    return parser.parse_args()


async def main() -> None:
    args = parse_args()
    fields = FieldSpec(
        question=args.question_field,
        ground_truth=args.answer_field,
        id=args.id_field,
    )
    samples = map_records(read_records(args.dataset), fields)
    if args.limit is not None:
        samples = samples[: args.limit]

    spec = EvaluationSpec(
        dataset=str(args.dataset),
        mapping=fields.to_dict(),
        subject={"answerer": args.answerer},
        judge={"type": args.judge},
        purpose=args.purpose,
        trigger=args.trigger,
        note=args.note,
    )
    store = JsonlStore(args.output)
    runner = Runner(store)
    evaluation = await runner.run(
        spec,
        samples,
        ANSWERERS[args.answerer](),
        JUDGES[args.judge](),
        run_id=args.run_id,
    )

    print("Trigger:", args.trigger)
    print(json.dumps(evaluation.summary(), ensure_ascii=False, indent=2))
    print("JSONL:", store.path)


if __name__ == "__main__":
    asyncio.run(main())
