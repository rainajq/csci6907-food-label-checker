import time
import json
import re

from . import inference
from .config import DIETARY_REQUIREMENTS
from .ocr import extract_text



def parse_b_response(raw_response, ocr_text):
    # Preserve the original strict parser.
    try:
        return inference.parse_architecture_a_response(raw_response)

    except ValueError as error:
        if str(error) != "Evidence must be a list.":
            raise

        cleaned = re.sub(
            r"^```(?:json)?\s*", "",
            raw_response.strip(), flags=re.IGNORECASE
        )
        cleaned = re.sub(r"\s*```$", "", cleaned).strip()

        parsed = json.loads(cleaned)
        evidence = parsed.get("evidence")

        if not isinstance(evidence, str):
            raise

        evidence = evidence.strip()

        if evidence and evidence in ocr_text:
            parsed["evidence"] = [evidence]

        elif str(parsed.get("decision", "")).strip().lower() in (
            "uncertain", "unclear"
        ):
            # Do not present a generated explanation as label evidence.
            parsed["evidence"] = []

        else:
            raise

        result = inference.parse_architecture_a_response(
            json.dumps(parsed)
        )

        result["parse_method"] = "b_evidence_string_normalized"

        return result


def run_architecture_b(product_id, image_path, requirement):
    if requirement not in DIETARY_REQUIREMENTS:
        raise ValueError(f"Unsupported requirement: {requirement}")

    start_time = time.perf_counter()

    result = {
        "architecture": "B",
        "product_id": product_id,
        "dietary_requirement": requirement,
        "model_id": inference.MODEL_ID,
        "decision": None,
        "explanation": None,
        "evidence": [],
        "word_boxes": [],
        "ocr_text": "",
        "inference_status": "Failed",
        "inference_time_seconds": None,
        "error": None,
    }

    try:
        ocr_result = extract_text(str(image_path))
        result["ocr_text"] = ocr_result["text"]
        result["word_boxes"] = ocr_result["word_boxes"]

        if not result["ocr_text"].strip():
            result.update({
                "decision": "Uncertain",
                "explanation": "No readable ingredient text was detected.",
                "inference_status": "Success",
            })
            return result
        inference.initialize()
        prompt = inference.build_architecture_b_prompt(
            result["ocr_text"], requirement
        )

        prompt += (
            "\\nEvidence must be a JSON array of strings. "
            "Use an empty array [] if no exact supporting quotation exists. "
            "Never return evidence as a single string."
        )

        messages = [
            {
                "role": "system",
                "content": [{
                    "type": "text",
                    "text": "Classify food ingredients using only the supplied label text. Return valid JSON."
                }],
            },
            {
                "role": "user",
                "content": [{"type": "text", "text": prompt}],
            },
        ]

        text = inference.processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )

        inputs = inference.processor(
            text=[text], padding=True, return_tensors="pt"
        ).to(inference.model.device)

        inference.torch.cuda.synchronize()
        with inference.torch.inference_mode():
            generated_ids = inference.model.generate(
                **inputs,
                max_new_tokens=256,
                do_sample=False,
            )
        inference.torch.cuda.synchronize()

        trimmed_ids = [
            output_ids[len(input_ids):]
            for input_ids, output_ids in zip(
                inputs.input_ids, generated_ids
            )
        ]

        raw_response = inference.processor.batch_decode(
            trimmed_ids,
            skip_special_tokens=True,
            clean_up_tokenization_spaces=False,
        )[0]

        result["raw_response"] = raw_response
        result.update(
            parse_b_response(raw_response, result["ocr_text"])
        )
        result["inference_status"] = "Success"

    except Exception as error:
        result["error"] = f"{type(error).__name__}: {error}"

    finally:
        result["inference_time_seconds"] = round(
            time.perf_counter() - start_time, 4
        )

    return result
