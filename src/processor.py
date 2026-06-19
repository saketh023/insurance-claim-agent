"""
processor.py — ClaimProcessor using the google-genai SDK (v1+).
"""
import json
import logging
import re
import time
from typing import Any, Dict, List

from google import genai
from google.genai import types
from PIL import Image

from src.prompt_builder import SYSTEM_PROMPT, build_prompt
from src.schema import (
    normalize_bool,
    normalize_claim_status,
    normalize_issue_type,
    normalize_object_part,
    normalize_risk_flags,
    normalize_severity,
)

logger = logging.getLogger(__name__)


# ── Rate-limit helpers ────────────────────────────────────────────────────────

def _parse_retry_delay(exc: Exception) -> float:
    """
    Extract the API-suggested retry delay from a 429 error.
    Falls back to 45 s if not parseable.
    """
    text = str(exc)
    m = re.search(r'retry\s+in\s+([0-9]+\.?[0-9]*)\s*s', text, re.IGNORECASE)
    if m:
        return float(m.group(1)) + 5.0
    m2 = re.search(r'retry_delay\s*\{\s*seconds:\s*([0-9]+)', text)
    if m2:
        return float(m2.group(1)) + 5.0
    return 45.0


def _is_daily_quota_error(exc: Exception) -> bool:
    s = str(exc)
    return 'PerDay' in s or 'per_day' in s.lower()


def _is_rate_limit_error(exc: Exception) -> bool:
    s = str(exc)
    return '429' in s or 'RESOURCE_EXHAUSTED' in s or 'quota' in s.lower()


# ── Rate-limit settings ────────────────────────────────────────────────────────
# Free tier: 15 RPM ≈ 1 req/4 s. Use 5 s to stay safely under.
_INTER_REQUEST_SLEEP = 5.0
_MAX_RETRIES = 3


class ClaimProcessor:
    """
    Wraps Gemini 2.0 Flash (multimodal) to process a single damage claim.

    One API call per claim:
        contents = [system_text, prompt_text, pil_image_1, pil_image_2, ...]
    """

    def __init__(self, api_key: str, model_name: str = "gemini-2.0-flash"):
        self.client = genai.Client(api_key=api_key)
        self.model_name = model_name
        self.request_count = 0
        self.total_input_chars = 0
        self.total_output_chars = 0

    # ── Public API ────────────────────────────────────────────────────────────

    def process_claim(
        self,
        claim: Dict[str, str],
        user_history: Dict[str, Dict[str, str]],
        requirements: List[Dict[str, str]],
        images: List[Image.Image],
        image_ids: List[str],
    ) -> Dict[str, Any]:
        """Process one claim and return a normalised output dict."""

        prompt_text = build_prompt(claim, user_history, requirements, image_ids)

        # Build content parts for the new SDK
        # Parts: [prompt_text, image1_part, image2_part, ...]
        parts: List[Any] = [prompt_text]
        for img in images:
            parts.append(img)

        config = types.GenerateContentConfig(
            system_instruction=SYSTEM_PROMPT,
            temperature=0.1,
            max_output_tokens=2048,
        )

        last_exc: Exception = Exception("Unknown error")

        for attempt in range(_MAX_RETRIES):
            try:
                time.sleep(_INTER_REQUEST_SLEEP)
                response = self.client.models.generate_content(
                    model=self.model_name,
                    contents=parts,
                    config=config,
                )
                self.request_count += 1
                raw = response.text.strip()
                self.total_input_chars += len(prompt_text)
                self.total_output_chars += len(raw)
                return self._parse_and_normalise(raw, claim, image_ids)

            except Exception as exc:
                last_exc = exc

                if _is_rate_limit_error(exc):
                    if _is_daily_quota_error(exc):
                        logger.error(
                            f"[{claim.get('user_id')}] DAILY QUOTA EXHAUSTED. "
                            "Please wait until midnight UTC or upgrade your API plan."
                        )
                        return self._fallback_output(claim, image_ids, "Daily quota exhausted")

                    wait_s = _parse_retry_delay(exc)
                    logger.warning(
                        f"[{claim.get('user_id')}] Rate-limit on attempt "
                        f"{attempt + 1}/{_MAX_RETRIES}. Waiting {wait_s:.0f}s ..."
                    )
                    time.sleep(wait_s)

                elif attempt < _MAX_RETRIES - 1:
                    sleep_s = 4.0 * (2 ** attempt)
                    logger.warning(
                        f"[{claim.get('user_id')}] attempt {attempt + 1} failed: {exc}. "
                        f"Retrying in {sleep_s:.0f}s ..."
                    )
                    time.sleep(sleep_s)
                else:
                    logger.warning(
                        f"[{claim.get('user_id')}] attempt {attempt + 1} failed: {exc}"
                    )

        logger.error(
            f"[{claim.get('user_id')}] all {_MAX_RETRIES} attempts failed. "
            f"Last error: {last_exc}"
        )
        return self._fallback_output(claim, image_ids, str(last_exc))

    # ── Private helpers ───────────────────────────────────────────────────────

    def _parse_and_normalise(
        self,
        raw_text: str,
        claim: Dict[str, str],
        image_ids: List[str],
    ) -> Dict[str, Any]:
        """Parse JSON response text, normalise every field to allowed values."""

        # Strip accidental markdown code fences
        text = re.sub(r'^```(?:json)?\s*', '', raw_text, flags=re.MULTILINE)
        text = re.sub(r'\s*```$', '', text, flags=re.MULTILINE)

        # Extract JSON object if surrounded by stray text
        m = re.search(r'\{.*\}', text, re.DOTALL)
        if m:
            text = m.group(0)

        try:
            data: Dict[str, Any] = json.loads(text)
        except json.JSONDecodeError as exc:
            logger.error(
                f"[{claim.get('user_id')}] JSON parse error: {exc}\n"
                f"Raw (first 300): {raw_text[:300]}"
            )
            return self._fallback_output(claim, image_ids, f"JSON parse error: {exc}")

        claim_object = claim.get("claim_object", "unknown")

        return {
            "evidence_standard_met": normalize_bool(
                data.get("evidence_standard_met", "false")
            ),
            "evidence_standard_met_reason": str(
                data.get("evidence_standard_met_reason", "")
            ).strip(),
            "risk_flags": normalize_risk_flags(data.get("risk_flags", "none")),
            "issue_type": normalize_issue_type(data.get("issue_type", "unknown")),
            "object_part": normalize_object_part(
                data.get("object_part", "unknown"), claim_object
            ),
            "claim_status": normalize_claim_status(
                data.get("claim_status", "not_enough_information")
            ),
            "claim_status_justification": str(
                data.get("claim_status_justification", "")
            ).strip(),
            "supporting_image_ids": self._normalise_img_ids(
                data.get("supporting_image_ids", "none"), image_ids
            ),
            "valid_image": normalize_bool(data.get("valid_image", "false")),
            "severity": normalize_severity(data.get("severity", "unknown")),
        }

    @staticmethod
    def _normalise_img_ids(value: Any, valid_ids: List[str]) -> str:
        raw = str(value).strip()
        if not raw or raw.lower() == "none":
            return "none"
        ids = [i.strip() for i in raw.split(";") if i.strip()]
        valid = [i for i in ids if i in valid_ids]
        return ";".join(valid) if valid else "none"

    @staticmethod
    def _fallback_output(
        claim: Dict[str, str],
        image_ids: List[str],
        reason: str,
    ) -> Dict[str, Any]:
        return {
            "evidence_standard_met": "false",
            "evidence_standard_met_reason": (
                f"Automated processing failed; manual review required. ({reason[:120]})"
            ),
            "risk_flags": "manual_review_required",
            "issue_type": "unknown",
            "object_part": "unknown",
            "claim_status": "not_enough_information",
            "claim_status_justification": (
                "Automated review could not complete. Manual adjuster review required."
            ),
            "supporting_image_ids": "none",
            "valid_image": "false",
            "severity": "unknown",
        }
