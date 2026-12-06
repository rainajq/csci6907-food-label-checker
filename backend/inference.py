"""Original notebook inference functions. Service serializes access to globals."""
import json
import re
import time
from datetime import datetime, timezone
from pathlib import Path
from PIL import Image
from .config import DIETARY_REQUIREMENTS, calculate_sha256, load_asset
from .model_loader import load_model
from .ocr import extract_text

# Lazy import allows deterministic tests without GPU/model packages.
def repair_json(*args, **kwargs):
    from json_repair import repair_json as repair
    return repair(*args, **kwargs)

_model_cfg = load_asset("config/shared_vlm_config.json")
_a = load_asset("architecture_a/prompt_config.json")
_c = load_asset("architecture_c/extraction_config.json")
_f = load_asset("fallback/fallback_config.json")
_b = {
    "architecture_id": "B",
    "prompt_version": "b_v1",
    "system_prompt": (
        "You are a food-label dietary classification assistant. "
        "Assess only the supplied ingredient text and dietary requirement. "
        "Do not assume missing ingredients or use outside knowledge. "
        "Return valid JSON only."
    ),
    "generation_config": {
    "max_new_tokens": 256,
    "do_sample": False
}
}
annotation_policy = load_asset("config/annotation_policy.json")
MODEL_ID = _model_cfg["model_id"]
MODEL_REVISION = _model_cfg["model_revision"]
ARCHITECTURE_A_ID = _a["architecture_id"]
A_PROMPT_VERSION = _a["prompt_version"]
A_SYSTEM_PROMPT = _a["system_prompt"]
A_REQUIREMENT_NAMES = {"vegan": "Vegan", "vegetarian": "Lacto-ovo vegetarian", "gluten_free": "Gluten-free"}
A_REQUIREMENT_POLICIES = _a["requirement_policies"]
A_OUTPUT_SCHEMA = _a["output_schema"]
A_GENERATION_CONFIG = _a["generation_config"].copy()
A_MAX_NEW_TOKENS = A_GENERATION_CONFIG["max_new_tokens"]
C_ARCHITECTURE_ID = _c["architecture_id"]
C_EXTRACTION_PROMPT_VERSION = _c["prompt_version"]
C_SYSTEM_PROMPT = _c["system_prompt"]
C_USER_PROMPT = _c["user_prompt"]
C_GENERATION_CONFIG = _c["generation_config"].copy()
C_REQUIRED_FIELDS = _c["required_fields"]
C_NULLABLE_STRING_FIELDS = ["product_name", "ingredients_text", "serving_size"]
C_LIST_FIELDS = ["ingredients", "allergen_statements", "precautionary_warnings", "dietary_claims", "unreadable_text"]
C_PANEL_STATUS_VALUES = _c["ingredient_panel_status_values"]
C_FALLBACK_OUTPUT_SCHEMA = {"assessments": [{"ingredient_id": "U001", "status": "Compatible", "explanation": "Brief classification rationale."}]}
C_FALLBACK_VALID_STATUSES = _f["valid_statuses"]
C_OPT_FALLBACK_VERSION = _f["fallback_version"]
C_OPT_FALLBACK_SIGNATURE = _f["fallback_signature"]
C_FINAL_RULE_SIGNATURE = _f["rule_signature"]
C_OPT_FALLBACK_SYSTEM_PROMPT = _f["system_prompt"]
C_OPT_FALLBACK_GENERATION_CONFIG = _f["generation_config"].copy()
C_OPT_FALLBACK_MAX_NEW_TOKENS = C_OPT_FALLBACK_GENERATION_CONFIG["max_new_tokens"]

def initialize():
    global torch, model, processor, process_vision_info
    torch, model, processor, process_vision_info = load_model()


def build_architecture_a_prompt(requirement):
    """
    Construct the complete prompt for a dietary requirement.

    Parameters
    ----------
    requirement : str
        vegan, vegetarian or gluten_free.

    Returns
    -------
    str
        Complete requirement-specific user prompt.
    """

    if requirement not in DIETARY_REQUIREMENTS:
        raise ValueError(
            f"Unsupported dietary requirement: {requirement}"
        )

    requirement_name = A_REQUIREMENT_NAMES[requirement]

    requirement_policy = A_REQUIREMENT_POLICIES[requirement]

    prompt = (
        f"Dietary requirement: {requirement_name}\n\n"
        f"Requirement-specific policy:\n"
        f"{requirement_policy}\n\n"
        f"Analyze the supplied food-label image.\n\n"
        f"{A_OUTPUT_SCHEMA}"
    )

    return prompt


def build_architecture_b_prompt(text, requirement):
    if requirement not in DIETARY_REQUIREMENTS:
        raise ValueError(f"Unsupported requirement: {requirement}")

    requirement_name = A_REQUIREMENT_NAMES[requirement]

    return (
        f"Dietary requirement: {requirement_name}\n\n"
        f"Ingredient text extracted using OCR:\n{text}\n\n"
        "Determine whether the ingredients satisfy the dietary "
        "requirement. Use only the supplied text. Do not assume "
        "missing information. If the text is incomplete or ambiguous, "
        "return Uncertain.\n\n"
        'Return JSON with exactly these fields: '
        '"decision", "explanation", and "evidence". '
        'Decision must be Suitable, Not suitable, or Uncertain. '
        "Evidence must contain exact quotations from the supplied text."
    )



def parse_architecture_a_response(raw_response):
    """
    Parse and validate the VLM's JSON response.

    Invalid responses are recorded separately rather than
    silently converted into Uncertain dietary decisions.
    """

    cleaned_response = raw_response.strip()

    # Remove optional Markdown code fences.

    cleaned_response = re.sub(
        r"^```(?:json)?\s*",
        "",
        cleaned_response,
        flags=re.IGNORECASE
    )

    cleaned_response = re.sub(
        r"\s*```$",
        "",
        cleaned_response
    ).strip()

    parse_method = "strict_json"

    try:

        parsed = json.loads(cleaned_response)

    except json.JSONDecodeError:

        # Attempt syntactic JSON repair only.

        try:

            parsed = repair_json(
                cleaned_response,
                return_objects=True
            )

            parse_method = "repaired_json"

        except Exception as error:

            raise ValueError(
                f"Unable to parse model response: {error}"
            )

    # Require a JSON object.

    if not isinstance(parsed, dict):

        raise ValueError(
            "Model response is not a JSON object."
        )

    required_fields = {
        "decision",
        "explanation",
        "evidence"
    }

    if not required_fields.issubset(parsed):

        missing_fields = (
            required_fields - set(parsed)
        )

        raise ValueError(
            f"Missing response fields: {missing_fields}"
        )

    # Normalize equivalent capitalization and terminology.
    # No dietary classification is performed here.

    decision_mapping = {
        "suitable": "Suitable",
        "not suitable": "Not suitable",
        "uncertain": "Uncertain",
        "unclear": "Uncertain"
    }

    raw_decision = parsed["decision"]

    if not isinstance(raw_decision, str):

        raise ValueError(
            "Decision must be a string."
        )

    decision_key = raw_decision.strip().lower()

    if decision_key not in decision_mapping:

        raise ValueError(
            f"Invalid decision class: {raw_decision}"
        )

    decision = decision_mapping[decision_key]

    # Validate explanation.

    explanation = parsed["explanation"]

    if not isinstance(explanation, str):

        raise ValueError(
            "Explanation must be a string."
        )

    explanation = explanation.strip()

    if not explanation:

        raise ValueError(
            "Explanation is empty."
        )

    # Validate evidence quotations.

    evidence = parsed["evidence"]

    if not isinstance(evidence, list):

        raise ValueError(
            "Evidence must be a list."
        )

    if not all(
        isinstance(item, str)
        for item in evidence
    ):

        raise ValueError(
            "Every evidence item must be a string."
        )

    evidence = [
        item.strip()
        for item in evidence
        if item.strip()
    ]

    return {
        "decision": decision,
        "explanation": explanation,
        "evidence": evidence,
        "parse_method": parse_method
    }


def run_architecture_a(
    product_id,
    image_path,
    requirement
):
    """
    Run one end-to-end VLM dietary assessment.

    No OCR, keyword matching, external knowledge base or
    deterministic dietary decision rules are applied.

    Returns a standardized prediction record, including
    the raw model response and inference latency.
    """

    if requirement not in DIETARY_REQUIREMENTS:

        raise ValueError(
            f"Unsupported requirement: {requirement}"
        )

    image_path = Path(image_path)

    if not image_path.is_file():

        raise FileNotFoundError(image_path)

    # Initialize prediction record.

    result = {
        "architecture": ARCHITECTURE_A_ID,
        "product_id": product_id,
        "dietary_requirement": requirement,
        "model_id": MODEL_ID,
        "prompt_version": A_PROMPT_VERSION,
        "decision": None,
        "explanation": None,
        "evidence": [],
        "raw_response": None,
        "parse_method": None,
        "inference_status": "Failed",
        "inference_time_seconds": None,
        "generation_time_seconds": None,
        "generated_tokens": None,
        "generation_limit_reached": None,
        "peak_gpu_memory_gb": None,
        "error": None
    }

    inputs = None
    generated_ids = None
    generated_ids_trimmed = None

    torch.cuda.synchronize()

    start_time = time.perf_counter()

    torch.cuda.reset_peak_memory_stats()

    try:

        # Open the original benchmark image.

        with Image.open(image_path) as source_image:

            image = source_image.convert("RGB")

        # Construct the requirement-specific prompt.

        user_prompt = build_architecture_a_prompt(
            requirement
        )

        # Build the multimodal conversation.

        messages = [

            {
                "role": "system",
                "content": [
                    {
                        "type": "text",
                        "text": A_SYSTEM_PROMPT
                    }
                ]
            },

            {
                "role": "user",
                "content": [

                    {
                        "type": "image",
                        "image": image
                    },

                    {
                        "type": "text",
                        "text": user_prompt
                    }

                ]
            }

        ]

        # Apply the Qwen chat template.

        text = processor.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True
        )

        # Prepare visual inputs using Qwen's utilities.

        image_inputs, video_inputs = (
            process_vision_info(messages)
        )

        # Convert text and images into model inputs.

        inputs = processor(
            text=[text],
            images=image_inputs,
            videos=video_inputs,
            padding=True,
            return_tensors="pt"
        )

        inputs = inputs.to(model.device)

        # Measure generation latency separately.

        torch.cuda.synchronize()

        generation_start = time.perf_counter()

        # Run inference without gradient computation.

        with torch.inference_mode():

            generated_ids = model.generate(
                **inputs,
                **A_GENERATION_CONFIG
            )

        torch.cuda.synchronize()

        generation_time = (
            time.perf_counter() - generation_start
        )

        result["generation_time_seconds"] = round(
            generation_time,
            4
        )

        # Remove input prompt tokens from the output.

        generated_ids_trimmed = [

            output_ids[len(input_ids):]

            for input_ids, output_ids in zip(
                inputs.input_ids,
                generated_ids
            )

        ]

        generated_token_count = len(
            generated_ids_trimmed[0]
        )

        result["generated_tokens"] = (
            generated_token_count
        )

        result["generation_limit_reached"] = (
            generated_token_count >= A_MAX_NEW_TOKENS
        )

        # Decode the generated response.

        raw_response = processor.batch_decode(
            generated_ids_trimmed,
            skip_special_tokens=True,
            clean_up_tokenization_spaces=False
        )[0]

        result["raw_response"] = raw_response

        # Parse and validate the response.

        parsed_response = (
            parse_architecture_a_response(
                raw_response
            )
        )

        result.update(parsed_response)

        result["inference_status"] = "Success"

    except Exception as error:

        # Preserve failed inference records for analysis.

        result["error"] = (
            f"{type(error).__name__}: {error}"
        )

    finally:

        # Release temporary tensors without unloading
        # the shared VLM.

        del inputs
        del generated_ids
        del generated_ids_trimmed

        torch.cuda.synchronize()

        result["inference_time_seconds"] = round(
            time.perf_counter() - start_time,
            4
        )

        result["peak_gpu_memory_gb"] = round(
            torch.cuda.max_memory_allocated()
            / 1024**3,
            4
        )

    return result


def parse_architecture_c_response(raw_response):
    """
    Parse and validate a structured extraction response.

    Strict JSON is attempted first. JSON repair is used
    only when strict parsing fails.

    Missing required fields are treated as technical failures.
    """

    if not isinstance(raw_response, str):

        raise ValueError(
            "Model response must be a string."
        )

    if not raw_response.strip():

        raise ValueError(
            "Model returned an empty response."
        )

    cleaned_response = raw_response.strip()

    # Remove optional Markdown code fences.

    cleaned_response = re.sub(
        r"^\s*```(?:json)?\s*",
        "",
        cleaned_response,
        flags=re.IGNORECASE
    )

    cleaned_response = re.sub(
        r"\s*```\s*$",
        "",
        cleaned_response
    ).strip()

    # Attempt strict JSON parsing.

    try:

        parsed = json.loads(
            cleaned_response
        )

        parse_method = "strict_json"

    except json.JSONDecodeError:

        parsed = repair_json(
            cleaned_response,
            return_objects=True
        )

        parse_method = "repaired_json"

    # Validate the top-level object.

    if not isinstance(parsed, dict):

        raise ValueError(
            "Extraction response is not a JSON object."
        )

    # Reject missing or unexpected schema fields.

    missing_fields = [

        field for field in C_REQUIRED_FIELDS

        if field not in parsed

    ]

    unexpected_fields = [

        field for field in parsed

        if field not in C_REQUIRED_FIELDS

    ]

    if missing_fields:

        raise ValueError(
            f"Missing required fields: {missing_fields}"
        )

    if unexpected_fields:

        raise ValueError(
            f"Unexpected fields: {unexpected_fields}"
        )

    # Initialize validated extraction.

    extraction = {}

    # Validate nullable string fields.

    for field in C_NULLABLE_STRING_FIELDS:

        value = parsed[field]

        if value is None:

            extraction[field] = None

        elif isinstance(value, str):

            extraction[field] = (
                value.strip() or None
            )

        else:

            raise ValueError(
                f"{field} must be a string or null."
            )

    # Validate list fields.

    for field in C_LIST_FIELDS:

        value = parsed[field]

        if not isinstance(value, list):

            raise ValueError(
                f"{field} must be a list."
            )

        if not all(

            isinstance(item, str)

            for item in value

        ):

            raise ValueError(
                f"{field} must contain only strings."
            )

        extraction[field] = [

            item.strip()

            for item in value

            if item.strip()

        ]

    # Validate ingredient panel status.

    panel_status = parsed[
        "ingredient_panel_status"
    ]

    if not isinstance(panel_status, str):

        raise ValueError(
            "Ingredient panel status must be a string."
        )

    panel_status = panel_status.strip().lower()

    if panel_status not in C_PANEL_STATUS_VALUES:

        raise ValueError(

            f"Invalid ingredient panel status: "
            f"{panel_status}"

        )

    extraction[
        "ingredient_panel_status"
    ] = panel_status

    # Validate nutrition information.

    nutrition = parsed["nutrition"]

    if not isinstance(nutrition, list):

        raise ValueError(
            "Nutrition must be a list."
        )

    validated_nutrition = []

    nutrition_fields = {

        "name",

        "value",

        "unit",

        "basis"

    }

    for nutrient in nutrition:

        if not isinstance(nutrient, dict):

            raise ValueError(
                "Each nutrition entry must be an object."
            )

        if set(nutrient.keys()) != nutrition_fields:

            raise ValueError(
                "Invalid nutrition entry schema."
            )

        nutrient_name = nutrient["name"]

        nutrient_value = nutrient["value"]

        nutrient_unit = nutrient["unit"]

        nutrient_basis = nutrient["basis"]

        if not isinstance(nutrient_name, str):

            raise ValueError(
                "Nutrient name must be a string."
            )

        if not nutrient_name.strip():

            raise ValueError(
                "Nutrient name cannot be empty."
            )

        if (

            isinstance(nutrient_value, bool)

            or not isinstance(

                nutrient_value,

                (str, int, float)

            )

        ):

            raise ValueError(
                "Invalid nutrient value."
            )

        if not str(nutrient_value).strip():

            raise ValueError(
                "Nutrient value cannot be empty."
            )

        for value in [
            nutrient_unit,
            nutrient_basis
        ]:

            if (

                value is not None

                and not isinstance(value, str)

            ):

                raise ValueError(
                    "Nutrition unit and basis must "
                    "be strings or null."
                )

        validated_nutrition.append({

            "name": nutrient_name.strip(),

            "value": str(nutrient_value).strip(),

            "unit": nutrient_unit,

            "basis": nutrient_basis

        })

    extraction["nutrition"] = validated_nutrition

    # Record potential extraction inconsistencies.
    # These flags do not make dietary decisions or
    # silently change the extracted content.

    quality_flags = []

    ingredients_text = extraction[
        "ingredients_text"
    ]

    ingredients = extraction["ingredients"]

    if panel_status == "complete":

        if not ingredients_text:

            quality_flags.append(
                "complete_panel_missing_ingredients_text"
            )

        if not ingredients:

            quality_flags.append(
                "complete_panel_missing_ingredient_list"
            )

        if (

            ingredients_text

            and "[UNREADABLE]" in ingredients_text.upper()

        ):

            quality_flags.append(
                "complete_panel_contains_unreadable_text"
            )

        if any(

            "[UNREADABLE]" in ingredient.upper()

            for ingredient in ingredients

        ):

            quality_flags.append(
                "complete_panel_contains_unreadable_ingredient"
            )

    if panel_status == "absent" and (

        ingredients_text or ingredients

    ):

        quality_flags.append(
            "absent_panel_contains_ingredients"
        )

    if ingredients_text and not ingredients:

        quality_flags.append(
            "ingredient_statement_not_segmented"
        )

    if ingredients and not ingredients_text:

        quality_flags.append(
            "ingredient_list_without_verbatim_statement"
        )

    # Return validated extraction and parser metadata.

    return {

        "extraction": extraction,

        "parse_method": parse_method,

        "quality_flags": quality_flags

    }


def run_architecture_c(product_id, image_path):
    """
    Extract structured information from one food label image.

    The function performs no dietary classification.
    All extracted information is passed to subsequent
    Architecture C components.
    """

    image_path = Path(image_path)

    # Initialize the extraction record.

    result = {

        "architecture": C_ARCHITECTURE_ID,

        "product_id": str(product_id),

        "model_id": MODEL_ID,

        "model_revision": MODEL_REVISION,

        "prompt_version": C_EXTRACTION_PROMPT_VERSION,

        "benchmark_version": "v1.0",

        "annotation_policy_version": "1.3",

        "image_sha256": None,

        "extraction": None,

        "raw_response": None,

        "parse_method": None,

        "quality_flags": [],

        "inference_status": "Failed",

        "inference_time_seconds": None,

        "generation_time_seconds": None,

        "generated_tokens": None,

        "generation_limit_reached": None,

        "max_new_tokens": C_GENERATION_CONFIG[
            "max_new_tokens"
        ],

        "peak_gpu_memory_gb": None,

        "error": None

    }

    # Initialize temporary variables for safe cleanup.

    inputs = None

    generated_ids = None

    generated_ids_trimmed = None

    image = None

    image_inputs = None

    video_inputs = None

    messages = None

    torch.cuda.synchronize()

    inference_start = time.perf_counter()

    torch.cuda.reset_peak_memory_stats()

    try:

        # Verify that the input image exists.

        if not image_path.is_file():

            raise FileNotFoundError(
                f"Image not found: {image_path}"
            )

        # Record image identity for reproducibility.

        result["image_sha256"] = calculate_sha256(
            image_path
        )

        # Load the original food label image.

        with Image.open(image_path) as source_image:

            image = source_image.convert("RGB")

        # Construct the multimodal conversation.

        messages = [

            {

                "role": "system",

                "content": [

                    {

                        "type": "text",

                        "text": C_SYSTEM_PROMPT

                    }

                ]

            },

            {

                "role": "user",

                "content": [

                    {

                        "type": "image",

                        "image": image

                    },

                    {

                        "type": "text",

                        "text": C_USER_PROMPT

                    }

                ]

            }

        ]

        # Apply the same preprocessing pattern used
        # during Architecture A inference.

        text = processor.apply_chat_template(

            messages,

            tokenize=False,

            add_generation_prompt=True

        )

        image_inputs, video_inputs = (
            process_vision_info(messages)
        )

        inputs = processor(

            text=[text],

            images=image_inputs,

            videos=video_inputs,

            padding=True,

            return_tensors="pt"

        ).to(model.device)

        # Synchronize GPU for accurate generation timing.

        torch.cuda.synchronize()

        generation_start = time.perf_counter()

        # Run inference without gradient computation.

        with torch.inference_mode():

            generated_ids = model.generate(

                **inputs,

                **C_GENERATION_CONFIG

            )

        torch.cuda.synchronize()

        result["generation_time_seconds"] = round(

            time.perf_counter() - generation_start,

            4

        )

        # Remove the original input prompt from output.

        generated_ids_trimmed = [

            output_ids[len(input_ids):]

            for input_ids, output_ids in zip(

                inputs.input_ids,

                generated_ids

            )

        ]

        generated_tokens = int(

            len(generated_ids_trimmed[0])

        )

        result["generated_tokens"] = generated_tokens

        result["generation_limit_reached"] = (

            generated_tokens

            >= C_GENERATION_CONFIG["max_new_tokens"]

        )

        # Decode the generated extraction response.

        raw_response = processor.batch_decode(

            generated_ids_trimmed,

            skip_special_tokens=True,

            clean_up_tokenization_spaces=False

        )[0]

        result["raw_response"] = raw_response

        # Parse and validate the structured response.

        parsed_response = (
            parse_architecture_c_response(
                raw_response
            )
        )

        result["extraction"] = (
            parsed_response["extraction"]
        )

        result["parse_method"] = (
            parsed_response["parse_method"]
        )

        result["quality_flags"] = (
            parsed_response["quality_flags"]
        )

        # Flag token-limited outputs even when parsable.

        if result["generation_limit_reached"]:

            result["quality_flags"].append(
                "generation_token_limit_reached"
            )

        result["inference_status"] = "Success"

    except Exception as error:

        # Preserve failed attempts for later evaluation.

        result["error"] = (

            f"{type(error).__name__}: {str(error)}"

        )

        result["inference_status"] = "Failed"

    finally:

        # Release temporary inference objects.

        del inputs

        del generated_ids

        del generated_ids_trimmed

        del image_inputs

        del video_inputs

        del messages

        del image

        torch.cuda.synchronize()

        result["inference_time_seconds"] = round(

            time.perf_counter() - inference_start,

            4

        )

        result["peak_gpu_memory_gb"] = round(

            torch.cuda.max_memory_allocated()

            / (1024 ** 3),

            4

        )

    return result


def build_c_fallback_prompt(task):

    """Build a restricted text-only fallback prompt."""

    unknown_items = [

        {
            "ingredient_id": f"U{index:03d}",
            "ingredient": item["ingredient"]
        }

        for index, item in enumerate(
            task["unknown_ingredients"],
            start=1
        )

    ]

    prepared = task["prepared_evidence"]

    payload = {

        "dietary_requirement": task["dietary_requirement"],

        "annotation_policy": annotation_policy,

        "unresolved_ingredients": unknown_items,

        "visible_label_context": {

            "ingredients": prepared["ingredients"],

            "allergen_statements": (
                prepared["allergen_statements"]
            ),

            "precautionary_warnings": (
                prepared["precautionary_warnings"]
            ),

            "dietary_claims": prepared["dietary_claims"],

            "ingredient_panel_status": (
                prepared["ingredient_panel_status"]
            )

        },

        "recognized_claims": task["recognized_claims"],

        "output_schema": C_FALLBACK_OUTPUT_SCHEMA

    }

    prompt = json.dumps(
        payload,
        ensure_ascii=False,
        indent=2
    )

    return prompt, unknown_items


def build_c_optimized_fallback_prompt(task):

    """Replace the original output schema with a compact schema."""

    original_prompt, expected_items = (
        build_c_fallback_prompt(task)
    )

    payload = json.loads(original_prompt)

    # Replace only the expected response structure.

    payload["output_schema"] = {

        item["ingredient_id"]: (
            "Compatible | Prohibited | Ambiguous | Unknown"
        )

        for item in expected_items

    }

    prompt = json.dumps(

        payload,

        ensure_ascii=False,

        separators=(",", ":")

    )

    return prompt, expected_items


def reject_c_duplicate_json_keys(pairs):

    """Reject duplicate keys during strict JSON parsing."""

    result = {}

    for key, value in pairs:

        if key in result:

            raise ValueError(
                f"Duplicate JSON key: {key}"
            )

        result[key] = value

    return result


def parse_c_optimized_fallback_response(
    raw_response,
    expected_items
):

    """Validate compact ingredient classifications."""

    cleaned = raw_response.strip()

    # Remove optional Markdown fences.

    cleaned = re.sub(

        r"^```(?:json)?\s*",

        "",

        cleaned,

        flags=re.IGNORECASE

    )

    cleaned = re.sub(

        r"\s*```$",

        "",

        cleaned

    )

    # Require valid JSON.
    # Do not repair malformed compact responses.

    parsed = json.loads(

        cleaned,

        object_pairs_hook=reject_c_duplicate_json_keys

    )

    if not isinstance(parsed, dict):

        raise ValueError(
            "Fallback response must be a JSON object."
        )

    expected_lookup = {

        item["ingredient_id"]: item["ingredient"]

        for item in expected_items

    }

    # Require exact ingredient ID coverage.

    if set(parsed.keys()) != set(expected_lookup.keys()):

        missing = set(expected_lookup) - set(parsed)

        unexpected = set(parsed) - set(expected_lookup)

        raise ValueError(

            f"Ingredient coverage mismatch. "

            f"Missing: {sorted(missing)}. "

            f"Unexpected: {sorted(unexpected)}."

        )

    status_lookup = {

        status.casefold(): status

        for status in C_FALLBACK_VALID_STATUSES

    }

    validated = []

    normalized_status_count = 0

    # Preserve the original ingredient order.

    for ingredient_id, ingredient in expected_lookup.items():

        raw_status = parsed[ingredient_id]

        if not isinstance(raw_status, str):

            raise ValueError(

                f"Non-string status for {ingredient_id}."

            )

        normalized_status = status_lookup.get(

            raw_status.strip().casefold()

        )

        if normalized_status is None:

            raise ValueError(

                f"Invalid ingredient status: {raw_status!r} "

                f"for {ingredient_id}."

            )

        if raw_status != normalized_status:

            normalized_status_count += 1

        validated.append({

            "ingredient_id": ingredient_id,

            "ingredient": ingredient,

            "status": normalized_status,

            # No explanation was generated by the model.

            "explanation": None

        })

    return (

        validated,

        "Strict JSON",

        normalized_status_count

    )


def aggregate_c_fallback_decision(
    task,
    assessments,
    fallback_success=True,
    truncated=False
):

    """Combine ingredient classifications with rule restrictions."""

    allowed = task["allowed_decisions"]

    # Failed or truncated responses cannot establish
    # a new product-level decision.

    if not fallback_success or truncated:

        return {

            "decision": "Uncertain",

            "decision_source": "Preserved deterministic uncertainty",

            "explanation": (
                "Fallback assessment was unsuccessful "
                "or incomplete."
            ),

            "evidence": []

        }

    prohibited = [

        item for item in assessments

        if item["status"] == "Prohibited"

    ]

    unresolved = [

        item for item in assessments

        if item["status"] in ["Ambiguous", "Unknown"]

    ]

    # A newly identified prohibited ingredient
    # takes priority over existing uncertainty.

    if prohibited:

        decision = "Not suitable"

        explanation = (
            "Fallback identified a prohibited ingredient."
        )

        evidence = [

            item["ingredient"]

            for item in prohibited

        ]

    # Preserve unresolved ingredient-origin ambiguity.

    elif unresolved:

        decision = "Uncertain"

        explanation = (
            "One or more ingredients remain unresolved."
        )

        evidence = [

            item["ingredient"]

            for item in unresolved

        ]

    # All unknown ingredients were classified as
    # compatible, but existing restrictions still apply.

    elif assessments and "Suitable" in allowed:

        decision = "Suitable"

        explanation = (
            "All unresolved ingredients were classified "
            "as compatible and no deterministic "
            "restriction prevents suitability."
        )

        evidence = [

            item["ingredient"]

            for item in assessments

        ]

    else:

        decision = "Uncertain"

        explanation = (
            "Existing deterministic restrictions "
            "prevent a Suitable decision."
        )

        evidence = []

    assert decision in allowed

    return {

        "decision": decision,

        "decision_source": "Rules plus LLM fallback",

        "explanation": explanation,

        "evidence": evidence

    }


def run_c_optimized_llm_fallback(task):

    """Classify unresolved ingredients using compact output."""

    start_time = time.perf_counter()

    result = {

        "task_id": task["task_id"],

        "product_id": task["product_id"],

        "dietary_requirement": task["dietary_requirement"],

        "architecture": "C",

        "model_id": MODEL_ID,

        "model_revision": MODEL_REVISION,

        "fallback_version": C_OPT_FALLBACK_VERSION,

        "fallback_signature": C_OPT_FALLBACK_SIGNATURE,

        "rule_signature": C_FINAL_RULE_SIGNATURE,

        "provisional_decision": task["provisional_decision"],

        "allowed_decisions": task["allowed_decisions"],

        "unknown_ingredient_count": len(
            task["unknown_ingredients"]
        ),

        "assessments": [],

        "raw_response": None,

        "parse_method": None,

        "normalized_status_count": 0,

        "generated_tokens": None,

        "generation_limit_reached": False,

        "fallback_status": "Failed",

        "fallback_time_seconds": None,

        "error": None

    }

    inputs = None

    generated_ids = None

    try:

        prompt, expected_items = (
            build_c_optimized_fallback_prompt(task)
        )

        messages = [

            {

                "role": "system",

                "content": [

                    {

                        "type": "text",

                        "text": C_OPT_FALLBACK_SYSTEM_PROMPT

                    }

                ]

            },

            {

                "role": "user",

                "content": [

                    {

                        "type": "text",

                        "text": prompt

                    }

                ]

            }

        ]

        # Apply the same shared model's chat template.

        text = processor.apply_chat_template(

            messages,

            tokenize=False,

            add_generation_prompt=True

        )

        # Supply text only, without images.

        inputs = processor(

            text=[text],

            padding=True,

            return_tensors="pt"

        ).to(model.device)

        # Generate compact ingredient classifications.

        with torch.inference_mode():

            generated_ids = model.generate(

                **inputs,

                **C_OPT_FALLBACK_GENERATION_CONFIG

            )

        # Remove the input prompt tokens.

        trimmed_ids = [

            output_ids[len(input_ids):]

            for input_ids, output_ids in zip(

                inputs.input_ids,

                generated_ids

            )

        ]

        result["generated_tokens"] = len(
            trimmed_ids[0]
        )

        result["generation_limit_reached"] = (

            result["generated_tokens"]

            >= C_OPT_FALLBACK_MAX_NEW_TOKENS

        )

        raw_response = processor.batch_decode(

            trimmed_ids,

            skip_special_tokens=True,

            clean_up_tokenization_spaces=False

        )[0]

        result["raw_response"] = raw_response

        # Validate exact ingredient coverage and statuses.

        (

            assessments,

            parse_method,

            normalized_status_count

        ) = parse_c_optimized_fallback_response(

            raw_response,

            expected_items

        )

        result["assessments"] = assessments

        result["parse_method"] = parse_method

        result["normalized_status_count"] = (
            normalized_status_count
        )

        result["fallback_status"] = "Success"

    except Exception as error:

        result["error"] = (

            f"{type(error).__name__}: {str(error)}"

        )

    finally:

        del inputs, generated_ids

    # Reuse the original deterministic aggregation logic.

    final = aggregate_c_fallback_decision(

        task,

        result["assessments"],

        fallback_success=(

            result["fallback_status"] == "Success"

        ),

        truncated=result["generation_limit_reached"]

    )

    result.update(final)

    result["fallback_time_seconds"] = round(

        time.perf_counter() - start_time,

        4

    )

    result["completed_at"] = datetime.now(

        timezone.utc

    ).isoformat()

    return result



def run_architecture_b(product_id, image_path, requirement):
    if requirement not in DIETARY_REQUIREMENTS:
        raise ValueError(f"Unsupported requirement: {requirement}")

    start_time = time.perf_counter()

    result = {
        "architecture": "B",
        "product_id": product_id,
        "dietary_requirement": requirement,
        "model_id": MODEL_ID,
        "prompt_version": "b_v1",
        "decision": None,
        "explanation": None,
        "evidence": [],
        "word_boxes": [],
        "ocr_text": "",
        "raw_response": None,
        "inference_status": "Failed",
        "inference_time_seconds": None,
        "generation_time_seconds": None,
        "error": None
    }

    try:
        # Extract text and word boxes using Tesseract.
        ocr_result = extract_text(str(image_path))

        result["ocr_text"] = ocr_result["text"]
        result["word_boxes"] = ocr_result["word_boxes"]

        # No readable text means the decision is Uncertain.
        if not result["ocr_text"].strip():
            result["decision"] = "Uncertain"
            result["explanation"] = "No readable ingredient text was detected."
            result["inference_status"] = "Success"
            return result

        # Build a text-only prompt.
        prompt = build_architecture_b_prompt(
            result["ocr_text"],
            requirement
        )

        messages = [
            {
                "role": "system",
                "content": [
                    {"type": "text", "text": _b["system_prompt"]}
                ]
            },
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": prompt}
                ]
            }
        ]

        text = processor.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True
        )

        inputs = processor(
            text=[text],
            padding=True,
            return_tensors="pt"
        ).to(model.device)

        # Run Qwen inference.
        torch.cuda.synchronize()
        generation_start = time.perf_counter()

        with torch.inference_mode():
            generated_ids = model.generate(
                **inputs,
                **_b["generation_config"]
            )

        torch.cuda.synchronize()
        result["generation_time_seconds"] = round(
            time.perf_counter() - generation_start, 4
        )

        trimmed_ids = [
            output_ids[len(input_ids):]
            for input_ids, output_ids in zip(
                inputs.input_ids, generated_ids
            )
        ]

        raw_response = processor.batch_decode(
            trimmed_ids,
            skip_special_tokens=True,
            clean_up_tokenization_spaces=False
        )[0]

        result["raw_response"] = raw_response

        # Reuse the existing response parser.
        parsed = parse_architecture_a_response(raw_response)
        result.update(parsed)
        result["inference_status"] = "Success"

    except Exception as error:
        result["error"] = f"{type(error).__name__}: {error}"

    finally:
        result["inference_time_seconds"] = round(
            time.perf_counter() - start_time, 4
        )

    return result
