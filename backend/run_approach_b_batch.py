
import csv
import json
from pathlib import Path

import torch

from . import inference

OCR_DIR = Path("outputs/ocr")
OUTPUT_DIR = Path("results")
OUTPUT_FILE = OUTPUT_DIR / "approach_b_predictions.csv"

REQUIREMENTS = ["vegan", "vegetarian", "gluten_free"]


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # Load the model once
    inference.initialize()

    ocr_files = sorted(OCR_DIR.glob("P*.json"))

    if not ocr_files:
        raise FileNotFoundError(f"No OCR JSON files found in {OCR_DIR}")

    rows = []

    for file_path in ocr_files:
        with open(file_path, encoding="utf-8") as file:
            ocr_data = json.load(file)

        product_id = ocr_data["product_id"]
        ocr_text = ocr_data.get("text", "")

        for requirement in REQUIREMENTS:
            print(f"Processing {product_id}: {requirement}")

            try:
                if not ocr_text.strip():
                    decision = "Uncertain"
                    status = "Success"
                    error = ""
                else:
                    prompt = inference.build_architecture_b_prompt(
                        ocr_text, requirement
                    )

                    messages = [
                        {
                            "role": "system",
                            "content": [{
                                "type": "text",
                                "text": (
                                    "Classify food ingredients using only "
                                    "the supplied label text. Return valid JSON."
                                ),
                            }],
                        },
                        {
                            "role": "user",
                            "content": [{"type": "text", "text": prompt}],
                        },
                    ]

                    text = inference.processor.apply_chat_template(
                        messages,
                        tokenize=False,
                        add_generation_prompt=True,
                    )

                    inputs = inference.processor(
                        text=[text],
                        padding=True,
                        return_tensors="pt",
                    ).to(inference.model.device)

                    with torch.inference_mode():
                        generated_ids = inference.model.generate(
                            **inputs,
                            max_new_tokens=256,
                            do_sample=False,
                        )

                    trimmed_ids = [
                        output_ids[len(input_ids):]
                        for input_ids, output_ids in zip(
                            inputs.input_ids, generated_ids
                        )
                    ]

                    response = inference.processor.batch_decode(
                        trimmed_ids,
                        skip_special_tokens=True,
                        clean_up_tokenization_spaces=False,
                    )[0]

                    parsed = inference.parse_architecture_a_response(response)
                    decision = parsed.get("decision", "Uncertain")
                    status = "Success"
                    error = ""

            except Exception as e:
                decision = "Uncertain"
                status = "Failed"
                error = str(e)
                print(f"Error: {error}")

            rows.append({
                "product_id": product_id,
                "dietary_requirement": requirement,
                "predicted_decision": decision,
                "inference_status": status,
                "error": error,
            })

    with open(OUTPUT_FILE, "w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)

    print(f"\nSaved {len(rows)} predictions to {OUTPUT_FILE}")


if __name__ == "__main__":
    main()
