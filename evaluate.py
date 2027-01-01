#!/usr/bin/env python3
"""Evaluate a JSON list of predictions using the packaged CMedCalc-Bench metrics."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, Iterable, List

from src.data_utils import SPLIT_FILES, load_split, resolve_split
from src.metrics import aggregate_results, evaluate_example


def evaluate_predictions(
    predictions: List[Dict[str, Any]], splits: Iterable[str]
) -> Dict[str, Any]:
    """Score submitted predictions, reporting coverage of the selected dataset."""
    selected = list(dict.fromkeys(resolve_split(split) for split in splits))
    if not selected:
        raise ValueError("Select at least one split.")
    if not isinstance(predictions, list):
        raise ValueError("Prediction file must contain a JSON list.")

    # IDs are local to their split, not globally unique.
    datasets = {}
    for split in selected:
        examples = load_split(split)
        datasets[split] = {example["id"]: example for example in examples}
        if len(datasets[split]) != len(examples):
            raise ValueError(f"Dataset has duplicate IDs in split {split!r}.")

    results = []
    seen = set()
    for row_number, row in enumerate(predictions, start=1):
        if not isinstance(row, dict):
            raise ValueError(f"Prediction row {row_number} must be an object.")
        if not {"id", "split", "prediction"} <= row.keys():
            raise ValueError(f"Prediction row {row_number} requires id, split and prediction.")
        if not isinstance(row["split"], str):
            raise ValueError(f"Prediction row {row_number}: split must be a string.")
        try:
            split = resolve_split(row["split"])
        except ValueError as exc:
            raise ValueError(f"Prediction row {row_number}: {exc}") from exc
        if split not in datasets:
            continue
        example_id = row["id"]
        if type(example_id) is not int:
            raise ValueError(f"Prediction row {row_number}: id must be an integer.")
        if not isinstance(row["prediction"], str):
            raise ValueError(f"Prediction row {row_number}: prediction must be a string.")
        key = (split, example_id)
        if key in seen:
            raise ValueError(f"Duplicate prediction for {split}:{example_id}.")
        if example_id not in datasets[split]:
            raise ValueError(f"Unknown example ID {example_id} in split {split!r}.")
        seen.add(key)
        results.append(evaluate_example(row["prediction"], datasets[split][example_id], split))

    if not results:
        raise ValueError("No predictions matched the selected splits.")

    summary = aggregate_results(results)
    coverage_by_split = {}
    for split, dataset in datasets.items():
        evaluated = summary["by_split"].get(split, {}).get("n", 0)
        total = len(dataset)
        coverage_by_split[split] = {
            "evaluated": evaluated,
            "total": total,
            "missing": total - evaluated,
            "coverage": round(evaluated / total, 4) if total else 0.0,
        }
    total = sum(len(dataset) for dataset in datasets.values())
    summary["coverage"] = {
        "evaluated": len(results),
        "total": total,
        "missing": total - len(results),
        "coverage": round(len(results) / total, 4) if total else 0.0,
        "by_split": coverage_by_split,
    }
    return {"summary": summary, "results": results}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pred", type=Path, required=True, help="JSON list of predictions")
    parser.add_argument("--split", nargs="+", default=list(SPLIT_FILES),
                        help="Selected splits (default: all four)")
    parser.add_argument("--out", type=Path, required=True, help="Output JSON file")
    args = parser.parse_args()

    try:
        with args.pred.open(encoding="utf-8") as handle:
            predictions = json.load(handle)
        report = evaluate_predictions(predictions, args.split)
        if args.out.resolve() == args.pred.resolve():
            raise ValueError("Output must not overwrite the prediction file.")
        args.out.parent.mkdir(parents=True, exist_ok=True)
        with args.out.open("w", encoding="utf-8") as handle:
            json.dump(report, handle, ensure_ascii=False, indent=2)
            handle.write("\n")
    except (OSError, ValueError) as exc:
        parser.error(str(exc))

    summary = report["summary"]
    print(f"Accuracy on submitted predictions: {summary['accuracy']:.2%} "
          f"({summary['n_correct']}/{summary['n']})")
    coverage = summary["coverage"]
    print(f"Dataset coverage: {coverage['evaluated']}/{coverage['total']} "
          f"({coverage['coverage']:.2%})")
    if coverage["missing"]:
        print("Warning: partial coverage; accuracy is not a full-benchmark score.")
    print(f"Results saved to {args.out}")


if __name__ == "__main__":
    main()
