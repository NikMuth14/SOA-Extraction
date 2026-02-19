# SOA Extractor — v3.0 (Opus Pipeline)

Extracts Schedule of Assessments (SOA) / Schedule of Events (SOE) tables from clinical trial protocol PDFs and converts them into structured **USDM-compliant JSON**.

## What's New in v3.0

| Feature | v3.0 (Opus) |
|---|---|
| **Model** | `us.anthropic.claude-opus-4-6-v1` (via AWS Bedrock) |
| **`activityIds`** | `Activity_N` ID strings (e.g. `"Activity_11"`) — not names |
| **`activitydescription`** | New field: `["Vital signs/Temperature(X)", "NPI-X(Xb)", ...]` — activity name + exact marker |
| **Instance `name` / `label`** | Combined visit + timing: `"Visit 1 Week -2"` |
| **Instance `description`** | Fixed value: `"Procedure for SOA"` |
| **Encounter `name` / `label`** | Combined visit + timing: `"Visit 1 Week -2"` |
| **Categories vs Activities** | Explicitly differentiated — categories have `childIds`, leaf activities have `[]` |
| **Footnotes** | Verbatim capture including marker explanations (X = ..., Xa = ...) |

---

## Pipeline Steps

```
PDF
 └─ Step 1: Detect SOA pages (pdfplumber keyword + table heuristics)
 └─ Step 2: Render SOA pages to PNG images
 └─ Step 3: Extract table grids (pdfplumber native parser)
          + Cross-check with Claude Vision (Sonnet) to fill gaps
 └─ Step 4: Merge multi-page tables into one grid
 └─ Step 5: Validate grid (row/col counts, marker statistics)
 └─ Step 6: Claude Opus LLM → Revised USDM JSON
 └─ Step 7: Save JSON + README + raw OCR grid
```

---

## Prerequisites

- Python 3.10+
- AWS account with Bedrock access enabled for:
  - `us.anthropic.claude-opus-4-6-v1` (Opus — for USDM conversion)
  - `us.anthropic.claude-sonnet-4-5-20250929-v1:0` (Sonnet — for Vision cross-check)
- AWS credentials with `bedrock:InvokeModel` permission

---

## Setup

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

### 2. Configure AWS credentials

Copy `.env.example` to `.env` and fill in your credentials:

```bash
cp .env.example .env
```

```
AWS_ACCESS_KEY_ID=your_aws_access_key_here
AWS_SECRET_ACCESS_KEY=your_aws_secret_key_here
AWS_REGION=us-east-1
```

---

## Usage

### Command line

```bash
python opus_soa_extraction.py path/to/protocol.pdf
python opus_soa_extraction.py path/to/protocol.pdf --label "MyStudy"
```

### As a module (integrate into your pipeline)

```python
from opus_soa_extraction import run_opus_pipeline

json_path, readme_path = run_opus_pipeline(
    pdf_path="path/to/protocol.pdf",
    label="MyStudy"          # optional, defaults to PDF filename
)

# json_path  → path to the saved USDM JSON file
# readme_path → path to the saved markdown validation summary
```

---

## Output Files

All outputs are saved to `json_outputs/` (created automatically):

| File | Description |
|---|---|
| `opus_<label>_<timestamp>.json` | Full USDM JSON |
| `opus_<label>_<timestamp>_README.md` | Human-readable validation summary grouped by visit |
| `opus_<label>_<timestamp>_ocr_grid.txt` | Raw OCR grid used as LLM input (for debugging) |

Page images are saved to `image_outputs/opus_<label>_<timestamp>/`.

---

## Output JSON Format

### `ScheduledActivityInstance`

```json
{
  "id": "ScheduledActivityInstance_3",
  "name": "Visit 3 Week 0",
  "label": "Visit 3 Week 0",
  "description": "Procedure for SOA",
  "activityIds": ["Activity_5", "Activity_11", "Activity_14"],
  "activitydescription": [
    "Informed Consent(X)",
    "Vital signs/Temperature(X)",
    "ECG(Xa)"
  ],
  "encounterId": "Encounter_3",
  "epochId": "StudyEpoch_1"
}
```

### `Activity` (leaf)

```json
{
  "id": "Activity_11",
  "name": "Vital signs/Temperature",
  "label": "Vital signs/Temperature",
  "description": "",
  "childIds": [],
  "instanceType": "Activity"
}
```

### `Activity` (category)

```json
{
  "id": "Activity_10",
  "name": "Clinical Assessments",
  "label": "Clinical Assessments",
  "description": "",
  "childIds": ["Activity_11", "Activity_12", "Activity_13"],
  "instanceType": "Activity"
}
```

### `Encounter`

```json
{
  "id": "Encounter_3",
  "name": "Visit 3 Week 0",
  "label": "Visit 3 Week 0",
  "description": "Week 0"
}
```

---

## Marker Conventions

| Marker in PDF | Recorded as |
|---|---|
| `X`, `x`, `✓`, `•` | `X` |
| `P` | `P` |
| `Xa`, `Xb`, `Xc`, `Xd`, `Xe` | Exact marker (e.g. `Xa`) |
| `240 min`, `3 to 14 days`, etc. | Exact text as printed |
| Empty cell | Not included in `activityIds` |

---

## Integration Notes

- `run_opus_pipeline()` returns `(json_path, readme_path)` — both are absolute paths to the saved files.
- The function calls `sys.exit(1)` on fatal errors (no SOA pages found, LLM failure). Wrap in a try/except if integrating into a larger pipeline:

```python
import sys

try:
    json_path, readme_path = run_opus_pipeline(pdf_path)
except SystemExit:
    # Handle extraction failure
    pass
```

- Output directories (`json_outputs/`, `image_outputs/`) are created relative to `opus_soa_extraction.py`'s location.
- AWS credentials are loaded from a `.env` file in the same directory, or from environment variables directly.
