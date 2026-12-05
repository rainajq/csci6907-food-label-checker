"""Frozen rule engine: original notebook functions plus asset initialization."""
import re
import time
import unicodedata
from .config import DIETARY_REQUIREMENTS, load_asset

C_RULE_POLICY_CONFIG = load_asset("knowledge_base/rule_policy_config.json")
C_KB_SIGNATURE = load_asset("knowledge_base/knowledge_base_manifest.json")["knowledge_base_signature"]
_cfg = load_asset("rules/rule_engine_config.json")
C_RULE_VERSION = _cfg["rule_version"]
C_RULE_ROUTING_VERSION = load_asset("rules/fallback_routing_config.json")["routing_version"]
C_WARNING_PATTERN = _cfg["warning_pattern"]
C_ALLERGEN_PATTERN = _cfg["allergen_pattern"]
C_QUANTITY_PREFIX_PATTERN = _cfg["quantity_prefix_pattern"]
C_EVIDENCE_MARKER_PATTERN = re.compile(
    rf"(?P<warning>{C_WARNING_PATTERN})|(?P<allergen>{C_ALLERGEN_PATTERN})",
    flags=re.IGNORECASE
)
c_kb_record_lookup = {r["ingredient_id"]: r for r in load_asset("knowledge_base/ingredient_records.json")}
c_policy_record_lookup = {r["ingredient_id"]: r for r in load_asset("knowledge_base/policy_overrides.json")}
c_kb_alias_index = load_asset("knowledge_base/ingredient_alias_index.json")
c_policy_override_index = load_asset("knowledge_base/policy_override_index.json")
c_sorted_policy_aliases = sorted(c_policy_override_index, key=lambda value: (-len(value), value))
C_POLICY_PHRASE_PATTERN = re.compile(r"(?<!\w)(?:" + "|".join(re.escape(alias) for alias in c_sorted_policy_aliases) + r")(?!\w)")


def normalize_c_ingredient_name(value):

    """
    Normalize ingredient names for exact alias lookup.

    Preserve meaningful words and punctuation that may
    distinguish chemically different ingredients.
    """

    if value is None:

        return ""

    value = unicodedata.normalize(
        "NFKC",
        str(value)
    )

    value = value.casefold()

    # Standardize common Unicode punctuation.

    value = value.replace("’", "'")

    value = value.replace("‘", "'")

    value = value.replace("–", "-")

    value = value.replace("—", "-")

    # Normalize whitespace without removing meaningful
    # ingredient qualifiers.

    value = re.sub(
        r"\s+",
        " ",
        value
    )

    return value.strip()


def lookup_c_ingredient(ingredient_name):

    normalized_name = (

        normalize_c_ingredient_name(

            ingredient_name

        )

    )

    # Check the policy-specific supplement first.

    policy_matches = c_policy_override_index.get(

        normalized_name,

        []

    )

    if len(policy_matches) == 1:

        record = c_policy_record_lookup[

            policy_matches[0]

        ]

        return {

            "query": ingredient_name,

            "normalized_query": normalized_name,

            "match_status": "Policy match",

            "record": record

        }

    # Search the external taxonomy.

    taxonomy_matches = c_kb_alias_index.get(

        normalized_name,

        []

    )

    if len(taxonomy_matches) == 1:

        record = c_kb_record_lookup[

            taxonomy_matches[0]

        ]

        return {

            "query": ingredient_name,

            "normalized_query": normalized_name,

            "match_status": "Taxonomy match",

            "record": record

        }

    if len(taxonomy_matches) > 1:

        return {

            "query": ingredient_name,

            "normalized_query": normalized_name,

            "match_status": "Ambiguous alias",

            "candidate_ids": taxonomy_matches,

            "record": None

        }

    return {

        "query": ingredient_name,

        "normalized_query": normalized_name,

        "match_status": "Unknown ingredient",

        "record": None

    }


def unique_c_text(values):

    """Remove duplicate text while preserving order."""

    result = []

    seen = set()

    for value in values:

        if not isinstance(value, str):

            continue

        value = value.strip()

        normalized = normalize_c_ingredient_name(value)

        if normalized and normalized not in seen:

            seen.add(normalized)

            result.append(value)

    return result


def segment_c_evidence(text, default_type="ingredient"):

    """
    Segment text into actual ingredients, explicit
    allergen declarations and precautionary warnings.
    """

    result = {

        "ingredient": [],

        "allergen": [],

        "warning": []

    }

    if not isinstance(text, str) or not text.strip():

        return result

    current_type = default_type

    cursor = 0

    matches = list(
        C_EVIDENCE_MARKER_PATTERN.finditer(text)
    )

    for match in matches:

        # Save evidence preceding the new marker.

        preceding = text[cursor:match.start()].strip(
            " \n\t.;:"
        )

        if preceding:

            result[current_type].append(preceding)

        # Change context based on the matched marker.

        current_type = (

            "warning"

            if match.lastgroup == "warning"

            else "allergen"

        )

        cursor = match.end()

    remaining = text[cursor:].strip(
        " \n\t.;:"
    )

    if remaining:

        result[current_type].append(remaining)

    return result


def split_c_ingredients(text):

    """Split a declaration into candidate ingredients."""

    if not isinstance(text, str):

        return []

    text = re.sub(

        r"^\s*ingredients?\s*:\s*",

        "",

        text,

        flags=re.IGNORECASE

    )

    # Preserve the meaningful phrase before splitting
    # common compound ingredient separators.

    text = re.sub(

        r"\bmono\s*-\s*,\s*and\s+diglycerides\b",

        "mono- and diglycerides",

        text,

        flags=re.IGNORECASE

    )

    # Parenthetical components are retained as
    # separate candidate ingredients.

    parts = re.split(

        r"[,;()\[\]\n]+",

        text

    )

    cleaned_parts = []

    for part in parts:

        part = part.strip(" \t\n.:;")

        # Remove percentage-based ingredient prefixes.

        part = re.sub(

            C_QUANTITY_PREFIX_PATTERN,

            "",

            part,

            flags=re.IGNORECASE

        )

        # Remove trailing percentages.

        part = re.sub(

            r"\s+\d+(?:\.\d+)?\s*%\s*$",

            "",

            part

        )

        part = part.strip(" \t\n.:;")

        if part:

            cleaned_parts.append(part)

    return unique_c_text(cleaned_parts)


def assess_c_ingredient(ingredient, requirement):

    """Assess one ingredient using the frozen knowledge base."""

    normalized = normalize_c_ingredient_name(
        ingredient
    )

    # Exact lookup has the highest priority.

    exact_lookup = lookup_c_ingredient(ingredient)

    exact_record = exact_lookup["record"]

    if exact_record is not None:

        return {

            "ingredient": ingredient,

            "status": exact_record["dietary_status"][
                requirement
            ],

            "canonical_name": exact_record["canonical_name"],

            "match_method": exact_lookup["match_status"],

            "matched_alias": normalized,

            "ingredient_id": exact_record["ingredient_id"]

        }

    # An unresolved alias must not be arbitrarily
    # assigned to one ingredient record.

    if exact_lookup["match_status"] == "Ambiguous alias":

        return {

            "ingredient": ingredient,

            "status": "Unknown",

            "canonical_name": None,

            "match_method": "Ambiguous alias",

            "matched_alias": None,

            "ingredient_id": None

        }

    # Search policy-specific phrases in the candidate.

    phrase_matches = list(

        C_POLICY_PHRASE_PATTERN.finditer(normalized)

    )

    # A partial phrase match alone is not sufficient
    # to establish a prohibited ingredient.
    #
    # Unrecognized modifiers may change its meaning,
    # for example "artificial chicken flavor".

    if phrase_matches:

        return {

            "ingredient": ingredient,

            "status": "Unknown",

            "canonical_name": None,

            "match_method": "Partial policy phrase",

            "matched_alias": [

                match.group()

                for match in phrase_matches

            ],

            "ingredient_id": None

        }

    return {

        "ingredient": ingredient,

        "status": "Unknown",

        "canonical_name": None,

        "match_method": "No knowledge base match",

        "matched_alias": None,

        "ingredient_id": None

    }


def detect_c_dietary_claim(claims, requirement):

    """Return recognized explicit dietary claims."""

    accepted_claims = {

        normalize_c_ingredient_name(claim)

        for claim in C_RULE_POLICY_CONFIG[
            "dietary_claims"
        ][requirement]

    }

    recognized = []

    for claim in claims:

        normalized = normalize_c_ingredient_name(
            claim
        ).strip(" .!:")

        if normalized in accepted_claims:

            recognized.append(claim)

    return unique_c_text(recognized)


def prepare_c_label_evidence(extraction):

    """Construct separate evidence channels."""

    ingredient_text = extraction.get(
        "ingredients_text"
    )

    ingredient_list = extraction.get(
        "ingredients", []
    ) or []

    allergen_list = extraction.get(
        "allergen_statements", []
    ) or []

    warning_list = extraction.get(
        "precautionary_warnings", []
    ) or []

    claim_list = extraction.get(
        "dietary_claims", []
    ) or []

    ingredients = []

    allergens = []

    warnings = []

    preparation_flags = []

    # Prefer the verbatim ingredient declaration.

    if isinstance(ingredient_text, str) and ingredient_text.strip():

        segmented = segment_c_evidence(
            ingredient_text,
            default_type="ingredient"
        )

        for statement in segmented["ingredient"]:

            ingredients.extend(
                split_c_ingredients(statement)
            )

        allergens.extend(segmented["allergen"])

        warnings.extend(segmented["warning"])

        ingredient_source = "Verbatim ingredient text"

    else:

        # Use the ingredient list only when the
        # verbatim declaration is unavailable.

        ingredient_source = "Generated ingredient list"

        preparation_flags.append(
            "missing_verbatim_ingredient_text"
        )

        for statement in ingredient_list:

            segmented = segment_c_evidence(
                statement,
                default_type="ingredient"
            )

            for part in segmented["ingredient"]:

                ingredients.extend(
                    split_c_ingredients(part)
                )

            allergens.extend(segmented["allergen"])

            warnings.extend(segmented["warning"])

    # Reclassify warnings incorrectly placed in the
    # explicit allergen field.

    for statement in allergen_list:

        segmented = segment_c_evidence(
            statement,
            default_type="allergen"
        )

        allergens.extend(segmented["allergen"])

        warnings.extend(segmented["warning"])

    # Treat the warning field conservatively.
    # Do not promote warning-only evidence to
    # confirmed ingredient presence.

    for statement in warning_list:

        warnings.append(statement)

    ingredients = unique_c_text(ingredients)

    allergens = unique_c_text(allergens)

    warnings = unique_c_text(warnings)

    # Remove standalone unreadability placeholders
    # from ingredient lookup and retain a quality flag.

    if isinstance(ingredient_text, str):

        if re.search(
            r"\[unreadable\]",
            ingredient_text,
            flags=re.IGNORECASE
        ):

            preparation_flags.append(
                "unreadable_ingredient_text"
            )

    ingredients = [

        ingredient

        for ingredient in ingredients

        if normalize_c_ingredient_name(
            ingredient
        ) != "unreadable"

    ]

    return {

        "ingredients": ingredients,

        "allergen_statements": allergens,

        "precautionary_warnings": warnings,

        "dietary_claims": unique_c_text(claim_list),

        "ingredient_panel_status": extraction.get(
            "ingredient_panel_status",
            "uncertain"
        ),

        "ingredient_source": ingredient_source,

        "preparation_flags": preparation_flags

    }


def assess_c_allergen_terms(statement, requirement):

    """
    Identify relevant explicit allergen terms.

    Milk and eggs are permitted under the benchmark's
    lacto-ovo vegetarian policy.
    """

    text = normalize_c_ingredient_name(statement)

    # Avoid interpreting explicit absence statements
    # as confirmed allergen presence.

    if re.search(

        r"\b(?:free\s+from|free\s+of|does\s+not\s+contain"
        r"|contains\s+no|no\s+added)\b",

        text

    ):

        return []

    matches = []

    # Longest policy phrase matching prevents
    # overlapping matches within recognized phrases.

    for match in C_POLICY_PHRASE_PATTERN.finditer(text):

        alias = match.group()

        lookup = lookup_c_ingredient(alias)

        record = lookup["record"]

        if record is None:

            continue

        if record["dietary_status"][requirement] == "Prohibited":

            matches.append({

                "evidence": statement,

                "matched_alias": alias,

                "canonical_name": record["canonical_name"]

            })

    return matches


def assess_c_warnings(warnings, requirement):

    """Identify relevant precautionary warnings."""

    relevant = []

    for warning in warnings:

        matches = assess_c_allergen_terms(
            warning,
            requirement
        )

        if matches:

            relevant.extend(matches)

    return relevant


def resolve_c_origin_ambiguity(
    assessment,
    recognized_claims,
    requirement
):

    """Resolve policy-defined ambiguity when permitted."""

    if assessment["status"] != "Ambiguous":

        return False

    if not recognized_claims:

        return False

    # Restrict claim resolution to policy entries.
    # Do not automatically resolve every external
    # taxonomy ambiguity.

    if not str(
        assessment.get("ingredient_id", "")
    ).startswith("POL-"):

        return False

    if requirement == "gluten_free":

        return assessment["canonical_name"] in (

            C_RULE_POLICY_CONFIG[
                "conditional_gluten_ingredients"
            ]

        )

    return requirement in [

        "vegan",

        "vegetarian"

    ]


def run_c_deterministic_rules(
    extraction_record,
    requirement
):

    """
    Apply deterministic dietary rules to one
    extraction and one dietary requirement.

    Returns a provisional decision, supporting evidence,
    rule identifier and fallback routing information.
    """

    start_time = time.perf_counter()

    assert requirement in DIETARY_REQUIREMENTS

    product_id = extraction_record.get("product_id")

    # Initialize a consistent output record.

    result = {

        "architecture": "C",

        "product_id": product_id,

        "dietary_requirement": requirement,

        "rule_version": C_RULE_VERSION,

        "knowledge_base_signature": C_KB_SIGNATURE,

        "decision": None,

        "rule_id": None,

        "explanation": None,

        "evidence": [],

        "fallback_required": False,

        "fallback_reason": None,

        "ingredient_assessments": [],

        "prohibited_ingredients": [],

        "ambiguous_ingredients": [],

        "unknown_ingredients": [],

        "relevant_warnings": [],

        "explicit_allergen_conflicts": [],

        "recognized_claims": [],

        "resolved_ambiguities": [],

        "prepared_evidence": None,

        "rule_time_seconds": None

    }

    def finish(
        decision,
        rule_id,
        explanation,
        evidence=None,
        fallback_required=False,
        fallback_reason=None
    ):

        result.update({

            "decision": decision,

            "rule_id": rule_id,

            "explanation": explanation,

            "evidence": unique_c_text(evidence or []),

            "fallback_required": fallback_required,

            "fallback_reason": fallback_reason,

            "rule_time_seconds": round(

                time.perf_counter() - start_time,

                6

            )

        })

        return result

    # ------------------------------------------------------------
    # RULE 0: Technical extraction failure
    # ------------------------------------------------------------

    if extraction_record.get(
        "inference_status"
    ) != "Success":

        return finish(

            "Technical failure",

            "R0_TECHNICAL_FAILURE",

            "Structured extraction failed."

        )

    extraction = extraction_record.get("extraction")

    if not isinstance(extraction, dict):

        return finish(

            "Technical failure",

            "R0_TECHNICAL_FAILURE",

            "Structured extraction is unavailable."

        )

    # Prepare evidence channels.

    prepared = prepare_c_label_evidence(extraction)

    result["prepared_evidence"] = prepared

    recognized_claims = detect_c_dietary_claim(

        prepared["dietary_claims"],

        requirement

    )

    result["recognized_claims"] = recognized_claims

    # Assess every candidate ingredient.

    for ingredient in prepared["ingredients"]:

        assessment = assess_c_ingredient(

            ingredient,

            requirement

        )

        result["ingredient_assessments"].append(
            assessment
        )

        status = assessment["status"]

        if status == "Prohibited":

            result["prohibited_ingredients"].append(
                assessment
            )

        elif status == "Ambiguous":

            if resolve_c_origin_ambiguity(

                assessment,

                recognized_claims,

                requirement

            ):

                result["resolved_ambiguities"].append(
                    assessment
                )

            else:

                result["ambiguous_ingredients"].append(
                    assessment
                )

        elif status == "Unknown":

            result["unknown_ingredients"].append(
                assessment
            )

    # Evaluate explicit allergen declarations.

    for statement in prepared["allergen_statements"]:

        result["explicit_allergen_conflicts"].extend(

            assess_c_allergen_terms(

                statement,

                requirement

            )

        )

    # Evaluate precautionary warnings separately.

    result["relevant_warnings"] = assess_c_warnings(

        prepared["precautionary_warnings"],

        requirement

    )

    # ------------------------------------------------------------
    # RULE 1: Explicit prohibited ingredient
    # ------------------------------------------------------------

    if (

        result["prohibited_ingredients"]

        or result["explicit_allergen_conflicts"]

    ):

        evidence = [

            item["ingredient"]

            for item in result["prohibited_ingredients"]

        ] + [

            item["evidence"]

            for item in result["explicit_allergen_conflicts"]

        ]

        return finish(

            "Not suitable",

            "R1_EXPLICIT_CONFLICT",

            "Visible evidence establishes a prohibited "
            "ingredient or explicit allergen conflict.",

            evidence

        )

    # ------------------------------------------------------------
    # RULE 2: Relevant precautionary warning
    # ------------------------------------------------------------

    if result["relevant_warnings"]:

        return finish(

            "Uncertain",

            "R2_PRECAUTIONARY_WARNING",

            "A relevant precautionary warning is present.",

            [

                item["evidence"]

                for item in result["relevant_warnings"]

            ]

        )

    # ------------------------------------------------------------
    # RULE 3: Unresolved ingredient-origin ambiguity
    # ------------------------------------------------------------

    if result["ambiguous_ingredients"]:

        return finish(

            "Uncertain",

            "R3_ORIGIN_AMBIGUITY",

            "Ingredient origin cannot be resolved "
            "from the available label evidence.",

            [

                item["ingredient"]

                for item in result["ambiguous_ingredients"]

            ],

            fallback_required=bool(
                result["unknown_ingredients"]
            ),

            fallback_reason=(

                "Assess unknown ingredients for possible "
                "higher-priority explicit conflicts."

                if result["unknown_ingredients"]

                else None

            )

        )

    # ------------------------------------------------------------
    # RULE 4: Incomplete or unreadable evidence
    # ------------------------------------------------------------

    quality_flags = extraction_record.get(
        "quality_flags", []
    ) or []

    critical_flags = {

        "complete_panel_missing_ingredients_text",

        "complete_panel_missing_ingredient_list",

        "complete_panel_contains_unreadable_text",

        "complete_panel_contains_unreadable_ingredient",

        "absent_panel_contains_ingredients",

        "generation_token_limit_reached"

    }

    incomplete_evidence = (

        prepared["ingredient_panel_status"] != "complete"

        or not prepared["ingredients"]

        or bool(prepared["preparation_flags"])

        or bool(set(quality_flags) & critical_flags)

        or extraction_record.get(
            "generation_limit_reached",
            False
        )

    )

    if incomplete_evidence:

        return finish(

            "Uncertain",

            "R4_INCOMPLETE_EVIDENCE",

            "Available ingredient evidence is incomplete, "
            "unreadable or technically limited.",

            prepared["ingredients"],

            fallback_required=bool(
                result["unknown_ingredients"]
            ),

            fallback_reason=(

                "Assess visible unknown ingredients "
                "without inventing missing label information."

                if result["unknown_ingredients"]

                else None

            )

        )

    # ------------------------------------------------------------
    # RULE 5A: Unknown ingredient requires fallback
    # ------------------------------------------------------------

    if result["unknown_ingredients"]:

        return finish(

            "Uncertain",

            "R5A_FALLBACK_REQUIRED",

            "One or more ingredients could not be "
            "classified by the deterministic knowledge base.",

            [

                item["ingredient"]

                for item in result["unknown_ingredients"]

            ],

            fallback_required=True,

            fallback_reason="Unknown ingredient classification"

        )

    # ------------------------------------------------------------
    # RULE 5B: Sufficient evidence without conflict
    # ------------------------------------------------------------

    return finish(

        "Suitable",

        "R5B_NO_UNRESOLVED_CONFLICT",

        "Available label evidence is sufficient and "
        "contains no unresolved dietary conflict.",

        prepared["ingredients"] + recognized_claims

    )


def run_c_finalized_rules(
    extraction_record,
    requirement
):

    """
    Apply the validated deterministic engine and
    finalize fallback routing.

    The underlying knowledge base and provisional
    dietary decision remain unchanged.
    """

    result = run_c_deterministic_rules(
        extraction_record,
        requirement
    )

    result["routing_version"] = C_RULE_ROUTING_VERSION

    # Preserve the original routing decision.

    result["original_fallback_required"] = (
        result["fallback_required"]
    )

    # Route unknown ingredients even when a relevant
    # warning already establishes uncertainty.

    if (

        result["rule_id"] == "R2_PRECAUTIONARY_WARNING"

        and result["unknown_ingredients"]

    ):

        result["fallback_required"] = True

        result["fallback_reason"] = (

            "Assess unknown ingredients for possible "
            "explicit conflicts without overriding "
            "the relevant precautionary warning."

        )

    # Restrict the decisions available to the fallback.

    if result["fallback_required"]:

        if result["rule_id"] == "R5A_FALLBACK_REQUIRED":

            result["allowed_fallback_decisions"] = [

                "Suitable",

                "Not suitable",

                "Uncertain"

            ]

        else:

            result["allowed_fallback_decisions"] = [

                "Not suitable",

                "Uncertain"

            ]

    else:

        result["allowed_fallback_decisions"] = []

    return result


def make_c_synthetic_extraction(
    ingredients_text,
    allergens=None,
    warnings=None,
    claims=None,
    panel_status="complete",
    truncated=False,
    inference_status="Success",
    ingredient_list=None
):

    """Create a synthetic record for rule validation."""

    return {

        "product_id": "SYNTHETIC",

        "inference_status": inference_status,

        "generation_limit_reached": truncated,

        "quality_flags": [],

        "extraction": {

            "product_name": "Synthetic product",

            "ingredients_text": ingredients_text,

            "ingredients": (

                ingredient_list

                if ingredient_list is not None

                else split_c_ingredients(
                    ingredients_text or ""
                )

            ),

            "allergen_statements": allergens or [],

            "precautionary_warnings": warnings or [],

            "dietary_claims": claims or [],

            "ingredient_panel_status": panel_status,

            "serving_size": None,

            "nutrition": [],

            "unreadable_text": []

        }

    }
