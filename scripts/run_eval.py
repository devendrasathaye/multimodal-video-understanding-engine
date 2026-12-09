"""CLI script to run the reproducible evaluation harness and output JSON metrics."""

import argparse
from pathlib import Path

from video_ai.evals.harness import run_evaluation_suite


def main() -> None:
    parser = argparse.ArgumentParser(description="Run multimodal video evaluation suite.")
    parser.add_argument(
        "--annotations",
        type=Path,
        default=Path("evals/annotations/sample_01.json"),
        help="Path to ground-truth annotations JSON",
    )
    parser.add_argument(
        "--questions",
        type=Path,
        default=Path("evals/questions/sample_01.json"),
        help="Path to labelled evaluation questions JSON",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Optional path to write JSON report",
    )
    args = parser.parse_args()

    report = run_evaluation_suite(args.annotations, args.questions)
    rendered = report.model_dump_json(indent=2)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered, encoding="utf-8")
        print(f"Wrote evaluation report to {args.output}")
    else:
        print(rendered)


if __name__ == "__main__":
    main()
