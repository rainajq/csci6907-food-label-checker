
import json
import csv
from pathlib import Path

OCR_DIR = Path("outputs/ocr")
OUTPUT_FILE = Path("outputs/ocr_results.csv")

rows = []

for json_file in sorted(OCR_DIR.glob("*.json")):
    with open(json_file, "r", encoding="utf-8") as file:
        data = json.load(file)

    words = data.get("word_boxes", [])

    rows.append({
        "product_id": json_file.stem,
        "ocr_text": data.get("text", ""),
        "word_count": len(words),
        "average_confidence": (
            round(sum(word["confidence"] for word in words) / len(words), 2)
            if words else 0
        ),
    })

OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)

with open(OUTPUT_FILE, "w", newline="", encoding="utf-8") as file:
    writer = csv.DictWriter(
        file,
        fieldnames=[
            "product_id",
            "ocr_text",
            "word_count",
            "average_confidence",
        ],
    )
    writer.writeheader()
    writer.writerows(rows)

print(f"Exported {len(rows)} OCR results to {OUTPUT_FILE}")
