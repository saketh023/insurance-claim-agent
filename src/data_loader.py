"""
data_loader.py — CSV loaders for all input files.
"""
import csv
from pathlib import Path
from typing import List, Dict, Any


def load_csv(path: str) -> List[Dict[str, str]]:
    """Generic CSV loader; returns list of row dicts."""
    rows: List[Dict[str, str]] = []
    with open(path, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            # Skip completely blank rows
            if any(v.strip() for v in row.values() if v):
                rows.append(dict(row))
    return rows


def load_claims(path: str) -> List[Dict[str, str]]:
    """Load claims.csv (input-only rows)."""
    return load_csv(path)


def load_sample_claims(path: str) -> List[Dict[str, str]]:
    """Load sample_claims.csv (includes expected output columns)."""
    return load_csv(path)


def load_user_history(path: str) -> Dict[str, Dict[str, str]]:
    """Load user_history.csv; return dict keyed by user_id."""
    rows = load_csv(path)
    return {row["user_id"]: row for row in rows}


def load_evidence_requirements(path: str) -> List[Dict[str, str]]:
    """Load evidence_requirements.csv."""
    return load_csv(path)


def get_relevant_requirements(
    requirements: List[Dict[str, str]],
    claim_object: str,
) -> List[Dict[str, str]]:
    """
    Return requirements that apply to this claim_object.
    Includes rows where claim_object == 'all' or == the specific object.
    """
    return [
        r for r in requirements
        if r["claim_object"] in ("all", claim_object)
    ]
