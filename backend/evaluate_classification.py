from pathlib import Path

import csv
from collections import Counter

GROUND_TRUTH = Path("data/ground_truth.csv")
PREDICTIONS = Path("results/approach_b_predictions.csv")
OUTPUT = Path("results/approach_b_metrics.csv")

REQUIREMENTS = {
    "vegan": "vegan_gt",
    "vegetarian": "vegetarian_gt",
    "gluten_free": "gluten_free_gt",
}
LABELS = ["Suitable", "Not suitable", "Uncertain"]


def f1_score_for_label(actual, predicted, label):
    tp = sum(a == label and p == label for a, p in zip(actual, predicted))
    fp = sum(a != label and p == label for a, p in zip(actual, predicted))
    fn = sum(a == label and p != label for a, p in zip(actual, predicted))

    denominator = 2 * tp + fp + fn
    return 2 * tp / denominator if denominator else 0.0


def main():
    with open(GROUND_TRUTH, newline="", encoding="utf-8") as f:
        ground_truth = {
            row["product_id"]: row for row in csv.DictReader(f)
        }

    with open(PREDICTIONS, newline="", encoding="utf-8") as f:
        predictions = list(csv.DictReader(f))

    predictions = [
        row for row in predictions
        if row["inference_status"] == "Success"
    ]

    results = []

    for requirement, gt_column in REQUIREMENTS.items():
        rows = [
            row for row in predictions
            if row["dietary_requirement"] == requirement
        ]

        actual = [
            ground_truth[row["product_id"]][gt_column]
            for row in rows
        ]
        predicted = [row["predicted_decision"] for row in rows]

        if not rows:
            raise ValueError(f"No predictions found for {requirement}")

        macro_f1 = sum(
            f1_score_for_label(actual, predicted, label)
            for label in LABELS
        ) / len(LABELS)

        not_suitable_count = sum(a == "Not suitable" for a in actual)
        false_suitable_count = sum(
            a == "Not suitable" and p == "Suitable"
            for a, p in zip(actual, predicted)
        )

        fsr = (
            false_suitable_count / not_suitable_count
            if not_suitable_count else 0.0
        )

        results.append({
            "dietary_requirement": requirement,
            "macro_f1": round(macro_f1, 4),
            "false_suitable_rate": round(fsr, 4),
            "evaluated_count": len(rows),
            "actual_not_suitable_count": not_suitable_count,
            "false_suitable_count": false_suitable_count,
        })

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)

    with open(OUTPUT, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=results[0].keys())
        writer.writeheader()
        writer.writerows(results)

    print("Approach B evaluation results:")
    for result in results:
        print(
            f'{result["dietary_requirement"]}: '
            f'Macro F1 = {result["macro_f1"]:.4f}, '
            f'FSR = {result["false_suitable_rate"]:.4f}'
        )

    print(f"\nSaved metrics to {OUTPUT}")


if __name__ == "__main__":
    from pathlib import Path
    main()
