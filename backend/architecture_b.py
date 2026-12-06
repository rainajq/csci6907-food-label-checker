import time

from . import inference
from .config import DIETARY_REQUIREMENTS
from .ocr import extract_text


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
        result.update(inference.parse_architecture_a_response(raw_response))
        result["inference_status"] = "Success"

    except Exception as error:
        result["error"] = f"{type(error).__name__}: {error}"

    finally:
        result["inference_time_seconds"] = round(
            time.perf_counter() - start_time, 4
        )

    return result
