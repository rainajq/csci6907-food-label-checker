import hashlib
import json
import os
from pathlib import Path

ASSET_DIR = Path(os.environ.get("LABEL_LENS_ASSETS", Path(__file__).parent / "assets"))
DIETARY_REQUIREMENTS = ("vegan", "vegetarian", "gluten_free")

def load_asset(name):
    with (ASSET_DIR / name).open(encoding="utf-8") as handle:
        return json.load(handle)

def calculate_sha256(path):
    sha256 = hashlib.sha256()

    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(4096), b""):
            sha256.update(chunk)

    return sha256.hexdigest()

def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest()

def verify_assets():
    manifest = load_asset("knowledge_base/knowledge_base_manifest.json")
    policy_hash = calculate_sha256(ASSET_DIR / "config/annotation_policy.json")
    if policy_hash != manifest["annotation_policy_sha256"]:
        raise ValueError("Annotation policy hash mismatch")
    for name in ("ingredient_records.json", "ingredient_alias_index.json",
                 "policy_overrides.json", "policy_override_index.json", "rule_policy_config.json"):
        if calculate_sha256(ASSET_DIR / "knowledge_base" / name) != manifest["file_hashes"][name]:
            raise ValueError(f"Knowledge base hash mismatch: {name}")
    if digest({"knowledge_base_version": manifest["knowledge_base_version"],
               "annotation_policy_sha256": policy_hash,
               "file_hashes": manifest["file_hashes"]}) != manifest["knowledge_base_signature"]:
        raise ValueError("Knowledge base signature mismatch")
    rules = load_asset("rules/rule_engine_config.json")
    routing = load_asset("rules/fallback_routing_config.json")
    fallback = load_asset("fallback/fallback_config.json")
    identity = {"rule_version": rules["rule_version"],
                "routing_version": routing["routing_version"],
                "knowledge_base_signature": manifest["knowledge_base_signature"],
                "rule_configuration_sha256": calculate_sha256(ASSET_DIR / "rules/rule_engine_config.json"),
                "routing_configuration_sha256": calculate_sha256(ASSET_DIR / "rules/fallback_routing_config.json"),
                "source_snapshot_sha256": calculate_sha256(ASSET_DIR / "rules/rule_source_snapshot.py"),
                "annotation_policy_sha256": policy_hash}
    if digest(identity) != fallback["rule_signature"]:
        raise ValueError("Rule signature mismatch")
    if fallback["knowledge_base_signature"] != manifest["knowledge_base_signature"]:
        raise ValueError("Fallback knowledge base mismatch")
    model = load_asset("config/shared_vlm_config.json")
    for name in ("architecture_a/prompt_config.json", "architecture_c/extraction_config.json", "fallback/fallback_config.json"):
        cfg = load_asset(name)
        if (cfg["model_id"], cfg["model_revision"]) != (model["model_id"], model["model_revision"]):
            raise ValueError(f"Model identity mismatch: {name}")
    return True
