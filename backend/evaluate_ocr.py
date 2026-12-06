
import csv
import re
from pathlib import Path

BENCHMARK_DIR = Path.home() / "Downloads/Food_Label_Checker_Benchmark_v1.0"
GROUND_TRUTH_FILE = BENCHMARK_DIR / "ground_truth.csv"
OCR_FILE = Path("outputs/ocr_results.csv")
OUTPUT_FILE = Path("outputs/ocr_evaluation.csv")


def normalize(text):
    text = re.sub(r"<[^>]+>", " ", text)
    return re.findall(r"[a-z0-9]+", text.lower())


def edit_distance(reference, prediction):
    previous = list(range(len(prediction) + 1))

    for i, ref_word in enumerate(reference, start=1):
        current = [i]

        for j, pred_word in enumerate(prediction, start=1):
            cost = 0 if ref_word == pred_word else 1
            current.append(min(
                current[j - 1] + 1,
                previous[j] + 1,
                previous[j - 1] + cost
            ))

        previous = current

    return previous[-1]


with open(GROUND_TRUTH_FILE, newline="", encoding="utf-8-sig") as file:
    ground_truth = {
        row["product_id"]: row
        for row in csv.DictReader(file)
    }

with open(OCR_FILE, newline="", encoding="utf-8-sig") as file:
    ocr_results = {
        row["product_id"]: row
        for row in csv.DictReader(file)
    }

rows = []
total_errors = 0
total_reference_words = 0
heading_found = 0

for product_id, gt in ground_truth.items():
    if gt["extraction_evaluation_eligible"].strip().lower() not in ("true", "1", "yes"):
        continue

    if product_id not in ocr_results:
        continue

    reference = normalize(gt["ingredients_gt"])
    ocr_text = ocr_results[product_id]["ocr_text"]

    match = re.search(
        r"\|?\s*i?ngred\w*\s*[:\-]?\s*(.*?)(?=\b(?:contains|allergen|nutrition|storage|serving suggestions|best before)\b|$)",
        ocr_text,
        re.IGNORECASE
    )

    ingredient_text = match.group(1) if match else ""

    if match:
        heading_found += 1
    prediction = normalize(ingredient_text)

    errors = edit_distance(reference, prediction)
    word_error_rate = errors / len(reference) if reference else 0

    total_errors += errors
    total_reference_words += len(reference)

    rows.append({
        "product_id": product_id,
        "heading_detected": bool(match),
        "reference_word_count": len(reference),
        "ocr_word_count": len(prediction),
        "word_errors": errors,
        "word_error_rate": round(word_error_rate, 4),
    })

overall_wer = (
    total_errors / total_reference_words
    if total_reference_words else 0
)

for heading_status in (True, False):
    group = [
        row for row in rows
        if row["heading_detected"] == heading_status
    ]

    group_errors = sum(row["word_errors"] for row in group)
    group_words = sum(row["reference_word_count"] for row in group)

    group_wer = group_errors / group_words if group_words else 0

    label = "With heading" if heading_status else "Without heading"

    print(f"{label}: {len(group)} images, WER = {group_wer:.2%}")

OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)

with open(OUTPUT_FILE, "w", newline="", encoding="utf-8") as file:
    writer = csv.DictWriter(
        file,
        fieldnames=[
            "product_id",
            "heading_detected",
            "reference_word_count",
            "ocr_word_count",
            "word_errors",
            "word_error_rate",
        ],
    )
    writer.writeheader()
    writer.writerows(rows)

print(f"Images evaluated: {len(rows)}")
print(f"Total reference words: {total_reference_words}")
print(f"Total word errors: {total_errors}")
print(f"Overall Word Error Rate (WER): {overall_wer:.2%}")
print(f"Results saved to: {OUTPUT_FILE}")
print(f"Images with ingredient heading detected: {heading_found}")

print("\nImages without ingredient heading:")
for row in rows:
    if not row["heading_detected"]:
        print(row["product_id"])
