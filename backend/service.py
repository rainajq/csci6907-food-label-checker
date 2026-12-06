"""Single-image service; no benchmark labels or saved predictions are queried."""
from threading import Lock
from time import perf_counter
from uuid import uuid4
from . import inference, rules, architecture_b
from .config import DIETARY_REQUIREMENTS

_LOCK = Lock()

def _response(approach, requirement, decision, explanation, evidence, status, start, details):
    return {"architecture": approach, "dietary_requirement": requirement,
            "decision": decision, "explanation": explanation, "evidence": evidence,
            "inference_status": status, "inference_time_seconds": round(perf_counter()-start, 4),
            "model_id": inference.MODEL_ID, "model_revision": inference.MODEL_REVISION,
            "details": details}

def analyze(image_path, requirement, approach):
    if requirement not in DIETARY_REQUIREMENTS or approach not in ("A", "B", "C"):
        raise ValueError("Unsupported approach or requirement.")
    with _LOCK:
        start = perf_counter()
        product_id = uuid4().hex
        if approach == "A":
            inference.initialize()
            result = inference.run_architecture_a(product_id, image_path, requirement)
            original = result
            recovered = False
            if result["inference_status"] == "Failed" and result["generation_limit_reached"]:
                old = inference.A_MAX_NEW_TOKENS
                try:
                    inference.A_MAX_NEW_TOKENS = 1024
                    inference.A_GENERATION_CONFIG["max_new_tokens"] = 1024
                    result = inference.run_architecture_a(product_id, image_path, requirement)
                    recovered = True
                finally:
                    inference.A_MAX_NEW_TOKENS = old
                    inference.A_GENERATION_CONFIG["max_new_tokens"] = old
            success = result["inference_status"] == "Success"
            return _response("A", requirement, result["decision"] if success else None,
                result["explanation"] if success else "Model inference failed; no dietary assessment is available.",
                result["evidence"] if success else [], result["inference_status"], start,
                {"recovery_attempted": recovered, "generated_tokens": result["generated_tokens"],
                 "generation_limit_reached": result["generation_limit_reached"],
                 "parse_method": result["parse_method"], "initial_inference_status": original["inference_status"]})
        
        if approach == "B":
            result = architecture_b.run_architecture_b(
                product_id, image_path, requirement
            )

            success = result["inference_status"] == "Success"

            return _response(
                "B",
                requirement,
                result["decision"] if success else "Uncertain",
                result["explanation"] if success else "OCR or model inference failed.",
                result["evidence"] if success else [],
                result["inference_status"],
                start,
                {
                    "ocr_text": result["ocr_text"],
                    "word_boxes": result["word_boxes"],
                    "error": result["error"],
                    "raw_response": result.get("raw_response"),
                },
            )
        inference.initialize()
        extraction = inference.run_architecture_c(product_id, image_path)
        decision = rules.run_c_finalized_rules(extraction, requirement)
        final = decision
        status = extraction["inference_status"]
        fallback = None
        if decision["fallback_required"]:
            task = {"task_id": f"{product_id}:{requirement}", "product_id": product_id,
                    "dietary_requirement": requirement, "provisional_decision": decision["decision"],
                    "allowed_decisions": decision["allowed_fallback_decisions"],
                    "unknown_ingredients": decision["unknown_ingredients"],
                    "prepared_evidence": decision["prepared_evidence"],
                    "recognized_claims": decision["recognized_claims"]}
            fallback = inference.run_c_optimized_llm_fallback(task)
            final = fallback
            if fallback["fallback_status"] != "Success" or fallback["generation_limit_reached"]:
                status = "Failed"
        operational_decision = "Uncertain" if final["decision"] == "Technical failure" else final["decision"]
        evidence = final["evidence"]
        if fallback and final["decision"] == "Uncertain":
            evidence = rules.unique_c_text(decision["evidence"] + evidence)
        return _response("C", requirement, operational_decision, final["explanation"], evidence,
            status, start, {"extraction": extraction["extraction"], "quality_flags": extraction["quality_flags"],
                            "rule_id": decision["rule_id"], "provisional_decision": decision["decision"],
                            "deterministic_evidence": decision["evidence"], "fallback_used": fallback is not None,
                            "fallback_status": fallback["fallback_status"] if fallback else None,
                            "fallback_assessments": fallback["assessments"] if fallback else [],
                            "extraction_time_seconds": extraction["inference_time_seconds"],
                            "rule_time_seconds": decision["rule_time_seconds"],
                            "fallback_time_seconds": fallback["fallback_time_seconds"] if fallback else None})
