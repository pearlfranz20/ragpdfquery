#!/usr/bin/env python
"""
Run the DeepEval offline evaluation suite against app/eval/golden_dataset.jsonl
and persist results to the eval_runs table.

Usage:
    python scripts/run_eval.py [--dataset path/to/custom.jsonl]
    python scripts/run_eval.py --compare-tool-calling     # run twice, tool calling off then on, print the deltas
"""
import argparse
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.config import get_settings  # noqa: E402
from app.db import session_scope  # noqa: E402
from app.eval.deepeval_suite import DEFAULT_DATASET_PATH, run_eval_suite  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")


def _averages(results) -> dict[str, float]:
    by_metric: dict[str, list[float]] = {}
    for r in results:
        by_metric.setdefault(r.metric_name, []).append(r.score or 0.0)
    return {m: sum(s) / len(s) for m, s in by_metric.items()}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=str, default=str(DEFAULT_DATASET_PATH))
    parser.add_argument("--compare-tool-calling", action="store_true",
                        help="run the suite with tool calling off, then on, and print per-metric deltas")
    args = parser.parse_args()
    settings = get_settings()

    if args.compare_tool_calling:
        runs = {}
        for enabled in (False, True):
            settings.enable_tool_calling = enabled
            with session_scope() as db:
                runs[enabled] = _averages(run_eval_suite(db, dataset_path=Path(args.dataset)))
        print("\n=== Tool calling: off vs on ===")
        for metric in runs[True]:
            off, on = runs[False].get(metric, 0.0), runs[True][metric]
            print(f"{metric:30s} off={off:.3f}  on={on:.3f}  delta={on - off:+.3f}")
        return

    with session_scope() as db:
        results = run_eval_suite(db, dataset_path=Path(args.dataset))

    print("\n=== Eval Summary ===")
    for metric, avg in _averages(results).items():
        print(f"{metric:30s} avg={avg:.3f}")


if __name__ == "__main__":
    main()
