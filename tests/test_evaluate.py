import unittest
from unittest.mock import patch

from evaluate import evaluate_predictions


DATA = {
    "equation": [
        {"id": 1, "answer_final": {"value": "100", "unit": "kg"}},
        {"id": 2, "answer_final": {"value": "200", "unit": "kg"}},
    ],
    "score": [{"id": 1, "answer_final": "3"}],
    "semantic": [{"id": 1, "answer_final": "2级"}],
    "faithful": [{"id": 1, "answer_final": "不能计算"}],
}


def row(split, example_id=1, prediction="100"):
    return {"split": split, "id": example_id, "prediction": prediction}


class EvaluateTests(unittest.TestCase):
    def setUp(self):
        patcher = patch("evaluate.load_split", side_effect=DATA.__getitem__)
        patcher.start()
        self.addCleanup(patcher.stop)

    def test_split_scoped_ids_and_existing_metrics(self):
        report = evaluate_predictions(
            [row("equation", prediction="104"), row("rule", prediction="3"),
             row("semantic", prediction="1级"), row("faithful", prediction="无法计算")],
            ["equation", "score", "semantic", "faithful"],
        )
        self.assertEqual(report["summary"]["n"], 4)
        self.assertEqual(report["summary"]["n_correct"], 3)
        self.assertEqual(report["summary"]["accuracy"], 0.75)
        self.assertEqual([r["correct"] for r in report["results"]], [True, True, False, True])

    def test_partial_coverage_and_unsubmitted_split(self):
        summary = evaluate_predictions([row("equation")], ["equation", "score"])["summary"]
        self.assertEqual(summary["accuracy"], 1.0)
        self.assertEqual(summary["coverage"]["total"], 3)
        self.assertEqual(summary["coverage"]["missing"], 2)
        self.assertEqual(summary["coverage"]["by_split"]["score"]["evaluated"], 0)

    def test_unselected_rows_are_filtered(self):
        report = evaluate_predictions([row("equation"), row("score", prediction="3")], ["score"])
        self.assertEqual(report["summary"]["n"], 1)
        self.assertEqual(report["results"][0]["split"], "score")

    def test_duplicate_alias_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            evaluate_predictions([row("score"), row("rule-based")], ["score"])

    def test_unknown_id_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "Unknown example ID"):
            evaluate_predictions([row("equation", 999)], ["equation"])

    def test_unknown_split_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "Unknown split"):
            evaluate_predictions([row("invalid")], ["equation"])

    def test_invalid_schema_is_rejected(self):
        for bad in (None, {}, [None], [{"id": 1, "split": "equation"}],
                    [row("equation", True)], [row("equation", prediction=None)]):
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    evaluate_predictions(bad, ["equation"])

    def test_empty_selection_is_not_a_score(self):
        with self.assertRaisesRegex(ValueError, "No predictions matched"):
            evaluate_predictions([row("score")], ["equation"])


if __name__ == "__main__":
    unittest.main()
