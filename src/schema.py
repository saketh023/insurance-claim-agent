"""
schema.py — Allowed values and normalization for all output fields.
"""
from typing import List

# ── Allowed value lists ──────────────────────────────────────────────────────

ALLOWED_CLAIM_STATUS = [
    "supported",
    "contradicted",
    "not_enough_information",
]

ALLOWED_ISSUE_TYPES = [
    "dent", "scratch", "crack", "glass_shatter", "broken_part",
    "missing_part", "torn_packaging", "crushed_packaging",
    "water_damage", "stain", "none", "unknown",
]

ALLOWED_CAR_PARTS = [
    "front_bumper", "rear_bumper", "door", "hood", "windshield",
    "side_mirror", "headlight", "taillight", "fender",
    "quarter_panel", "body", "unknown",
]

ALLOWED_LAPTOP_PARTS = [
    "screen", "keyboard", "trackpad", "hinge", "lid",
    "corner", "port", "base", "body", "unknown",
]

ALLOWED_PACKAGE_PARTS = [
    "box", "package_corner", "package_side", "seal",
    "label", "contents", "item", "unknown",
]

ALLOWED_RISK_FLAGS = [
    "none", "blurry_image", "cropped_or_obstructed", "low_light_or_glare",
    "wrong_angle", "wrong_object", "wrong_object_part", "damage_not_visible",
    "claim_mismatch", "possible_manipulation", "non_original_image",
    "text_instruction_present", "user_history_risk", "manual_review_required",
]

ALLOWED_SEVERITY = ["none", "low", "medium", "high", "unknown"]

OBJECT_PARTS_MAP = {
    "car": ALLOWED_CAR_PARTS,
    "laptop": ALLOWED_LAPTOP_PARTS,
    "package": ALLOWED_PACKAGE_PARTS,
}

OUTPUT_COLUMNS = [
    "user_id", "image_paths", "user_claim", "claim_object",
    "evidence_standard_met", "evidence_standard_met_reason",
    "risk_flags", "issue_type", "object_part", "claim_status",
    "claim_status_justification", "supporting_image_ids",
    "valid_image", "severity",
]

# ── Allowed-value getters ─────────────────────────────────────────────────────

def get_allowed_parts(claim_object: str) -> List[str]:
    return OBJECT_PARTS_MAP.get(claim_object, ["unknown"])


# ── Normalization helpers ─────────────────────────────────────────────────────

def normalize_claim_status(value: str) -> str:
    v = str(value).strip().lower()
    return v if v in ALLOWED_CLAIM_STATUS else "not_enough_information"


def normalize_issue_type(value: str) -> str:
    v = str(value).strip().lower()
    return v if v in ALLOWED_ISSUE_TYPES else "unknown"


def normalize_object_part(value: str, claim_object: str) -> str:
    v = str(value).strip().lower()
    allowed = get_allowed_parts(claim_object)
    return v if v in allowed else "unknown"


def normalize_risk_flags(value: str) -> str:
    """Parse semicolon-separated flags; return 'none' if empty."""
    raw = str(value).strip()
    if not raw or raw.lower() == "none":
        return "none"
    flags = [f.strip().lower() for f in raw.split(";") if f.strip()]
    valid = [f for f in flags if f in ALLOWED_RISK_FLAGS and f != "none"]
    return ";".join(valid) if valid else "none"


def normalize_severity(value: str) -> str:
    v = str(value).strip().lower()
    return v if v in ALLOWED_SEVERITY else "unknown"


def normalize_bool(value) -> str:
    if isinstance(value, bool):
        return "true" if value else "false"
    v = str(value).strip().lower()
    return "true" if v in ("true", "yes", "1") else "false"
