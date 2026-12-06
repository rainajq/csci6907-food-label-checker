
import csv
import json
from pathlib import Path

from backend.ocr import extract_text

BENCHMARK_DIR = Path.home() / "Downloads/Food_Label_Checker_Benchmark_v1.0"
OUTPUT_DIR = Path("outputs/ocr")

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

with open(BENCHMARK_DIR / "model_inputs.csv", newline="") as file:
    images = list(csv.DictReader(file))

for i, item in enumerate(images, start=1):
    product_id = item["product_id"]
    image_path = BENCHMARK_DIR / item["relative_image_path"]

    result = extract_text(str(image_path))

    output = {
        "product_id": product_id,
        **result
    }

    output_path = OUTPUT_DIR / f"{product_id}.json"

    with open(output_path, "w") as file:
        json.dump(output, file, indent=2)

    print(f"Processed {i}/{len(images)}: {product_id}")

print(f"\nFinished! Saved {len(images)} OCR results to {OUTPUT_DIR}")
