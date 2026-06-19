# Multi-Modal Evidence Review System

An AI-powered insurance damage claims verification system using **Google Gemini 2.0 Flash** (multimodal). The system analyses submitted images alongside claim conversations, user history, and evidence requirements to produce structured verdicts.

---

## Project Structure

```
.
├── claims/                        # Dataset directory
│   ├── claims.csv                 # Test input rows
│   ├── sample_claims.csv          # Labeled examples for evaluation
│   ├── user_history.csv           # Per-user claim history
│   ├── evidence_requirements.csv  # Minimum evidence rules
│   └── images/
│       ├── sample/                # Images for sample_claims.csv
│       └── test/                  # Images for claims.csv
├── src/
│   ├── schema.py          # Allowed values + normalization helpers
│   ├── data_loader.py     # CSV loading utilities
│   ├── image_loader.py    # PIL image loading (with resize)
│   ├── prompt_builder.py  # Gemini system prompt + per-claim prompt
│   ├── processor.py       # ClaimProcessor (API call, retry, parse)
│   └── main.py            # Entry point → output.csv
├── evaluation/
│   ├── evaluate.py            # Run system on sample set; compute accuracy
│   ├── sample_output.csv      # Generated: system predictions on sample set
│   └── evaluation_report.md   # Generated: operational analysis
├── output.csv             # Generated: final predictions for claims.csv
├── requirements.txt
└── README.md
```

---

## Setup

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

### 2. Configure API key

Create a `.env` file in the project root:

```
GEMINI_API_KEY=your_api_key_here
```

---

## Running

### Step 1 — Evaluate on sample set (recommended first)

```bash
python evaluation/evaluate.py
```

This will:
- Process all 20 rows in `sample_claims.csv` using Gemini 2.0 Flash
- Compare predictions against ground-truth labels
- Print per-field accuracy to the console
- Write `evaluation/sample_output.csv`
- Write `evaluation/evaluation_report.md`

**Estimated time**: ~2–3 minutes

### Step 2 — Generate predictions for test set

```bash
python src/main.py
```

This will:
- Process all 44 rows in `claims.csv`
- Write `output.csv` with all required columns

**Estimated time**: ~4–6 minutes

---

## Key Design Decisions

| Decision | Rationale |
|----------|-----------|
| Single multimodal call per claim | All images sent in one request → minimises API calls |
| `response_mime_type="application/json"` | Forces clean JSON output, no markdown wrapping |
| `temperature=0.1` | Low temperature → deterministic, schema-faithful responses |
| Image resize to ≤ 1024px | Reduces token consumption without losing key visual detail |
| 0.6 s inter-request sleep | Stays well under 15 RPM free-tier limit |
| Exponential backoff (max 3) | Handles transient 429/5xx errors gracefully |
| Injection resistance in system prompt | Handles test cases with instructions in images/conversations |

---

## Output Column Reference

| Column | Description |
|--------|-------------|
| `evidence_standard_met` | `true` / `false` — does image set meet evidence requirements? |
| `evidence_standard_met_reason` | Short justification for evidence decision |
| `risk_flags` | Semicolon-separated flags or `none` |
| `issue_type` | Visible damage type (`dent`, `crack`, etc.) |
| `object_part` | Relevant part of the claimed object |
| `claim_status` | `supported` / `contradicted` / `not_enough_information` |
| `claim_status_justification` | Image-grounded explanation with image IDs |
| `supporting_image_ids` | Image IDs that support the decision |
| `valid_image` | `true` if images are usable for automated review |
| `severity` | `none` / `low` / `medium` / `high` / `unknown` |

---

## Submission Files

| File | Description |
|------|-------------|
| `code.zip` | This project directory (zip the entire folder) |
| `output.csv` | Predictions for `claims.csv` |
| `evaluation/evaluation_report.md` | Operational analysis |

### Creating code.zip

```powershell
Compress-Archive -Path ".\*" -DestinationPath "..\code.zip" -Force
```
"# insurance-claim-agent" 
