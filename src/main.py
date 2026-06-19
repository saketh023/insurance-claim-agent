"""
main.py — Entry point: process claims.csv → output.csv using Gemini 2.0 Flash.

Usage:
    python main.py
"""
import csv
import logging
import os
import sys
from pathlib import Path

from dotenv import load_dotenv
from tqdm import tqdm

# Allow running from project root
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.data_loader import (
    load_claims,
    load_user_history,
    load_evidence_requirements,
    get_relevant_requirements,
)
from src.image_loader import load_images
from src.processor import ClaimProcessor
from src.schema import OUTPUT_COLUMNS

# ── Logging ───────────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)

# ── Paths ─────────────────────────────────────────────────────────────────────
BASE_DIR  = Path(__file__).parent.parent          # project root
DATA_DIR  = BASE_DIR / "claims"                   # contains CSVs + images/

CLAIMS_CSV      = DATA_DIR / "claims.csv"
USER_HIST_CSV   = DATA_DIR / "user_history.csv"
EVIDENCE_CSV    = DATA_DIR / "evidence_requirements.csv"
OUTPUT_CSV      = BASE_DIR / "output.csv"


def main() -> None:
    # ── Load env + API key ────────────────────────────────────────────────────
    load_dotenv()
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        logger.error("GEMINI_API_KEY not set. Add it to your .env file.")
        sys.exit(1)

    # ── Load data ─────────────────────────────────────────────────────────────
    logger.info("Loading input data …")
    claims       = load_claims(str(CLAIMS_CSV))
    user_history = load_user_history(str(USER_HIST_CSV))
    evidence_req = load_evidence_requirements(str(EVIDENCE_CSV))
    logger.info(
        f"  {len(claims)} claims | "
        f"{len(user_history)} users | "
        f"{len(evidence_req)} evidence requirements"
    )

    # ── Init processor ────────────────────────────────────────────────────────
    processor = ClaimProcessor(api_key=api_key, model_name="gemini-2.5-flash")

    # ── Process each claim ────────────────────────────────────────────────────
    results = []
    for claim in tqdm(claims, desc="Processing claims", unit="claim"):
        uid = claim.get("user_id", "?")
        obj = claim.get("claim_object", "?")

        # Load images (PIL)
        images, image_ids = load_images(claim["image_paths"], str(DATA_DIR))
        if not images:
            logger.warning(f"  [{uid}] No images loaded — using fallback.")

        # Relevant evidence requirements
        requirements = get_relevant_requirements(evidence_req, obj)

        # Call LLM
        verdict = processor.process_claim(
            claim, user_history, requirements, images, image_ids
        )

        # Build output row
        row = {
            "user_id":      uid,
            "image_paths":  claim["image_paths"],
            "user_claim":   claim["user_claim"],
            "claim_object": obj,
            **verdict,
        }
        results.append(row)

        logger.info(
            f"  [{uid}] {obj} -> {verdict['claim_status']} "
            f"| severity={verdict['severity']} "
            f"| flags={verdict['risk_flags']}"
        )

    # ── Write output.csv ──────────────────────────────────────────────────────
    logger.info(f"Writing {len(results)} rows -> {OUTPUT_CSV}")
    with open(OUTPUT_CSV, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=OUTPUT_COLUMNS, quoting=csv.QUOTE_ALL)
        writer.writeheader()
        writer.writerows(results)

    logger.info("Done.")
    logger.info(f"  Total API calls : {processor.request_count}")


if __name__ == "__main__":
    main()
