"""Opus SOA Extraction Pipeline: PDF → SOA Detection → pdfplumber + Vision → Claude Opus LLM → USDM JSON.

This is a standalone pipeline using Claude Opus (anthropic.claude-opus-4-6-v1) with a revised
USDM output format:
  - activityIds contain Activity_N IDs (not activity names)
  - activitydescription field with marker annotations e.g. "Vital signs/Temperature(X)"
  - name/label on instances and encounters combine visit + timing e.g. "Visit 1 Week -2"
  - description = "Procedure for SOA" on ScheduledActivityInstances
  - Clear category vs leaf activity differentiation
  - Verbatim footnote capture with marker explanations

Flow:
  1. Accept a PDF file as input
  2. Detect SOA pages using pdfplumber heuristics
  3. Render SOA pages to images (for Vision cross-check)
  4. Extract table cell grids using pdfplumber native parser
  5. Cross-check with Claude Vision to fill any gaps pdfplumber misses
  6. Merge multi-page grids into one coherent table
  7. Feed the merged grid to Claude Opus LLM to produce revised USDM JSON
  8. Validate and save JSON + README

Usage:
    python opus_soa_extraction.py path/to/protocol.pdf
    python opus_soa_extraction.py path/to/protocol.pdf --label "MyStudy"
"""

import argparse
import base64
import io
import json
import os
import re
import sys
from datetime import datetime
from pathlib import Path

import boto3
import pdfplumber
from botocore.config import Config as BotoConfig
from dotenv import load_dotenv

# ── Setup ────────────────────────────────────────────────────────────────────
BASEDIR = os.path.abspath(os.path.dirname(__file__))
load_dotenv(os.path.join(BASEDIR, ".env"))

JSON_OUTPUT_DIR = os.path.join(BASEDIR, "json_outputs")
os.makedirs(JSON_OUTPUT_DIR, exist_ok=True)

IMAGE_OUTPUT_DIR = os.path.join(BASEDIR, "image_outputs")
os.makedirs(IMAGE_OUTPUT_DIR, exist_ok=True)

AWS_ACCESS_KEY_ID = os.getenv("AWS_ACCESS_KEY_ID")
AWS_SECRET_ACCESS_KEY = os.getenv("AWS_SECRET_ACCESS_KEY")
AWS_REGION = os.getenv("AWS_REGION", "us-east-1")

OPUS_MODEL_ID = "us.anthropic.claude-opus-4-6-v1"
VISION_MODEL_ID = "us.anthropic.claude-sonnet-4-5-20250929-v1:0"

ALLOWED_MARKERS = {"X", "x", "P", "Xa", "Xb", "Xc", "Xd", "Xe", "✓", "•", "Yes"}

SOA_KEYWORDS = [
    "schedule of assessments", "schedule of events", "schedule of activities",
    "schedule of evaluations", "schedule of procedures",
    "schedule of study procedures", "study procedures table", "time and events",
]

print(f"[OPUS STARTUP] AWS key loaded: {'YES' if AWS_ACCESS_KEY_ID else 'NO'}")
print(f"[OPUS STARTUP] Model: {OPUS_MODEL_ID}")

# ── AWS Clients ──────────────────────────────────────────────────────────────
_bedrock_client = None


def get_bedrock():
    """Lazy-init AWS Bedrock Runtime client."""
    global _bedrock_client
    if _bedrock_client is None:
        _bedrock_client = boto3.client(
            "bedrock-runtime",
            region_name=AWS_REGION,
            aws_access_key_id=AWS_ACCESS_KEY_ID,
            aws_secret_access_key=AWS_SECRET_ACCESS_KEY,
            config=BotoConfig(
                read_timeout=600,
                connect_timeout=10,
                retries={"max_attempts": 2},
            ),
        )
    return _bedrock_client


# ══════════════════════════════════════════════════════════════════════════════
# STEP 1: Detect SOA pages in PDF
# ══════════════════════════════════════════════════════════════════════════════

def find_soa_pages(pdf_path: str) -> list[int]:
    """Scan a PDF to identify pages containing SOA tables."""
    soa_pages = set()

    with pdfplumber.open(pdf_path) as pdf:
        total_pages = len(pdf.pages)

        for page_num, page in enumerate(pdf.pages, start=1):
            text = (page.extract_text() or "").lower()
            tables = page.extract_tables()

            has_keyword = any(kw in text for kw in SOA_KEYWORDS)
            has_table = bool(tables and any(len(t) > 2 for t in tables))

            if has_keyword and has_table:
                soa_pages.add(page_num)
                continue

            if has_table:
                for table in tables:
                    if len(table) < 4:
                        continue
                    table_text = " ".join(
                        str(cell).lower() for row in table for cell in row if cell
                    )
                    soa_indicators = [
                        "screening", "baseline", "follow-up", "follow up",
                        "washout", "period 1", "period 2", "day 1", "day -1",
                        "procedure", "assessment", "visit",
                    ]
                    matches = sum(1 for ind in soa_indicators if ind in table_text)
                    if matches >= 4:
                        soa_pages.add(page_num)
                        break

        # Iterative continuation page detection
        while True:
            continuation_pages = set()
            for pg in sorted(soa_pages):
                next_pg = pg + 1
                if next_pg <= total_pages and next_pg not in soa_pages:
                    next_page = pdf.pages[next_pg - 1]
                    next_text = (next_page.extract_text() or "").lower()
                    next_tables = next_page.extract_tables()
                    has_big_table = next_tables and any(len(t) > 3 for t in next_tables)
                    is_new_section = any(
                        heading in next_text
                        for heading in ["table of contents", "list of tables", "synopsis",
                                        "appendix", "references", "abbreviations"]
                    )
                    if has_big_table and not is_new_section:
                        continuation_pages.add(next_pg)
            if not continuation_pages:
                break
            soa_pages.update(continuation_pages)

        # Trailing page scan
        if soa_pages:
            last_page = max(soa_pages)
            for check_pg in range(last_page + 1, total_pages + 1):
                if check_pg not in soa_pages:
                    check_page = pdf.pages[check_pg - 1]
                    check_text = (check_page.extract_text() or "").lower()
                    check_tables = check_page.extract_tables()
                    is_new_section = any(
                        heading in check_text
                        for heading in ["table of contents", "list of tables", "synopsis",
                                        "appendix", "references", "abbreviations", "signature"]
                    )
                    if is_new_section:
                        break
                    has_table = check_tables and any(len(t) > 1 for t in check_tables)
                    if has_table:
                        soa_pages.add(check_pg)

    result = sorted(soa_pages)
    print(f"  [SOA DETECT] Found SOA content on pages: {result}")
    return result


# ══════════════════════════════════════════════════════════════════════════════
# STEP 2: Render PDF pages to images
# ══════════════════════════════════════════════════════════════════════════════

def render_pdf_pages(pdf_path: str, page_numbers: list[int],
                     resolution: int = 200, save_dir: str = None) -> list[dict]:
    """Convert PDF pages to PNG byte arrays using pdfplumber."""
    images = []
    with pdfplumber.open(pdf_path) as pdf:
        for page_num in page_numbers:
            if page_num < 1 or page_num > len(pdf.pages):
                print(f"  [PDF->IMG] Skipping invalid page {page_num}")
                continue

            page = pdf.pages[page_num - 1]
            page_image = page.to_image(resolution=resolution)

            buf = io.BytesIO()
            page_image.original.save(buf, format="PNG")
            png_bytes = buf.getvalue()

            images.append({
                "page_num": page_num,
                "raw_bytes": png_bytes,
            })
            print(f"  [PDF->IMG] Page {page_num} rendered ({len(png_bytes) // 1024} KB)")

            if save_dir:
                try:
                    img_path = os.path.join(save_dir, f"page_{page_num}.png")
                    with open(img_path, "wb") as f:
                        f.write(png_bytes)
                    print(f"  [PDF->IMG] Saved {img_path}")
                except Exception as e:
                    print(f"  [WARN] Failed to save image for page {page_num}: {e}")

    return images


# ══════════════════════════════════════════════════════════════════════════════
# STEP 3: pdfplumber native table extraction + Claude Vision cross-check
# ══════════════════════════════════════════════════════════════════════════════

# pdfplumber table settings tuned for dense SOA tables
_PLUMBER_TABLE_SETTINGS = {
    "vertical_strategy": "lines",
    "horizontal_strategy": "lines",
    "snap_tolerance": 3,
    "join_tolerance": 3,
    "edge_min_length": 3,
    "min_words_vertical": 1,
    "min_words_horizontal": 1,
    "intersection_tolerance": 3,
}

# Fallback settings when lines strategy finds nothing (text-based tables)
_PLUMBER_TABLE_SETTINGS_TEXT = {
    "vertical_strategy": "text",
    "horizontal_strategy": "text",
    "snap_tolerance": 5,
    "join_tolerance": 5,
    "min_words_vertical": 1,
    "min_words_horizontal": 1,
}


def _clean_cell(val) -> str:
    """Normalize a pdfplumber cell value to a clean string."""
    if val is None:
        return ""
    text = str(val).strip()
    text = re.sub(r"\r\n", "\n", text)
    text = re.sub(r"\r", "\n", text)
    text = re.sub(r"\n{2,}", "\n", text)
    text = re.sub(r"[ \t]{2,}", " ", text)
    return text.strip()


def _expand_merged_rows(table: list[list[str]]) -> list[list[str]]:
    """Handle col0 cells that contain multiple lines of text."""
    expanded = []
    for row in table:
        if not row:
            expanded.append(row)
            continue
        col0 = row[0]
        if "\n" in col0:
            parts = [p.strip() for p in col0.split("\n") if p.strip()]
            combined_name = " ".join(parts)
            expanded.append([combined_name] + row[1:])
        else:
            expanded.append(row)
    return expanded


def pdfplumber_extract_tables(pdf_path: str, page_num: int) -> list[list[list[str]]]:
    """Extract all tables from a single PDF page using pdfplumber."""
    with pdfplumber.open(pdf_path) as pdf:
        if page_num < 1 or page_num > len(pdf.pages):
            return []
        page = pdf.pages[page_num - 1]

        # Try line-based first
        raw_tables = page.extract_tables(_PLUMBER_TABLE_SETTINGS)
        if not raw_tables or all(len(t) < 2 for t in raw_tables):
            raw_tables = page.extract_tables(_PLUMBER_TABLE_SETTINGS_TEXT)

        tables = []
        for raw in raw_tables:
            if not raw:
                continue
            cleaned = [[_clean_cell(cell) for cell in row] for row in raw]
            cleaned = _expand_merged_rows(cleaned)
            cleaned = [row for row in cleaned if any(c for c in row)]
            if cleaned:
                tables.append(cleaned)

        return tables


VISION_CROSSCHECK_PROMPT = """You are given a page image from a clinical trial protocol's Schedule of Assessments (SOA) table.

A pdfplumber parser has already extracted the table below. Your job is to produce the COMPLETE, VERBATIM table from the image.

STRICT RULES — violations are not acceptable:
1. COUNT every visible row in the image. Your output MUST have exactly that many rows. Do NOT skip any row.
2. COUNT every visible column in the image. Every row in your output MUST have exactly that many columns.
3. Column 0 of each row = the FULL activity/procedure name exactly as printed.
   - If a cell's text wraps across multiple lines but is ONE activity, join the lines with a space into ONE name.
   - If a cell is a VERTICALLY MERGED cell containing MULTIPLE DISTINCT activity names, output them as ONE row with the names joined by " / ".
   - NEVER truncate or shorten activity names.
4. Other cells = the marker exactly as printed ("X", "P", "Xa", "Xb", "Xc", "240 min", etc.) or empty string "" if the cell is blank.
5. Row 0 = header row with visit/column labels exactly as printed.
6. Sub-header rows (e.g. a WEEK row under the VISIT row) must be included as their own row.
7. Do NOT omit rows with no markers — they are still activities.
8. Do NOT add any explanation, commentary, or markdown. Output ONLY the raw JSON array of arrays.

pdfplumber extracted table (use as a starting reference — correct and complete it from the image):
{plumber_grid_text}
"""


def vision_crosscheck(image_bytes: bytes, plumber_grid: list[list[str]]) -> list[list[str]]:
    """Send page image + pdfplumber grid to Claude Vision for gap-filling."""
    client = get_bedrock()

    if plumber_grid:
        grid_lines = []
        for r, row in enumerate(plumber_grid):
            grid_lines.append(f"Row {r}: " + " | ".join(f"[{c}] {cell}" for c, cell in enumerate(row)))
        plumber_grid_text = "\n".join(grid_lines)
    else:
        plumber_grid_text = "(pdfplumber found no table on this page)"

    prompt_text = VISION_CROSSCHECK_PROMPT.format(plumber_grid_text=plumber_grid_text)

    img_b64 = base64.b64encode(image_bytes).decode("utf-8")

    body = json.dumps({
        "anthropic_version": "bedrock-2023-05-31",
        "max_tokens": 16000,
        "messages": [{
            "role": "user",
            "content": [
                {
                    "type": "image",
                    "source": {
                        "type": "base64",
                        "media_type": "image/png",
                        "data": img_b64,
                    },
                },
                {"type": "text", "text": prompt_text},
            ],
        }],
    })

    response = client.invoke_model(
        modelId=VISION_MODEL_ID,
        contentType="application/json",
        accept="application/json",
        body=body,
    )
    result = json.loads(response["body"].read())
    raw_text = result["content"][0]["text"].strip()

    # Strip markdown fences
    raw_text = re.sub(r'^```(?:json)?\s*', '', raw_text)
    raw_text = re.sub(r'\s*```$', '', raw_text)

    try:
        corrected = json.loads(raw_text)
        if isinstance(corrected, list) and corrected:
            corrected = [[str(cell) if cell is not None else "" for cell in row] for row in corrected]
            return corrected
    except json.JSONDecodeError:
        pass

    print("  [VISION] Cross-check parse failed — keeping pdfplumber grid")
    return plumber_grid


def extract_all_tables_from_pages(pdf_path: str, images: list[dict]) -> list[dict]:
    """Extract tables from each SOA page using pdfplumber + Vision cross-check."""
    results = []
    for img in images:
        page_num = img["page_num"]
        raw_bytes = img["raw_bytes"]

        print(f"  [PLUMBER] Extracting tables from page {page_num}...")
        tables = pdfplumber_extract_tables(pdf_path, page_num)
        print(f"  [PLUMBER] Page {page_num}: found {len(tables)} table(s), "
              f"sizes: {[f'{len(t)}x{len(t[0]) if t else 0}' for t in tables]}")

        best_table = max(tables, key=lambda t: len(t) * len(t[0]) if t and t[0] else 0) if tables else []

        print(f"  [VISION] Cross-checking page {page_num} with Claude Vision...")
        corrected = vision_crosscheck(raw_bytes, best_table)

        if corrected and len(corrected) > len(best_table):
            print(f"  [VISION] Vision added {len(corrected) - len(best_table)} row(s) vs pdfplumber")
        elif corrected and corrected != best_table:
            print(f"  [VISION] Vision corrected cell values on page {page_num}")
        else:
            print(f"  [VISION] Vision confirmed pdfplumber grid on page {page_num}")

        final_table = corrected if corrected else best_table
        results.append({"page_num": page_num, "tables": [final_table] if final_table else []})

    return results


# ══════════════════════════════════════════════════════════════════════════════
# STEP 4: Merge multi-page tables into one coherent grid
# ══════════════════════════════════════════════════════════════════════════════

def merge_table_grids(page_results: list[dict]) -> list[list[str]]:
    """Merge tables from multiple pages into a single grid."""
    if not page_results:
        return []

    page_tables = []
    for pr in page_results:
        if pr["tables"]:
            biggest = max(pr["tables"], key=lambda t: len(t))
            page_tables.append({"page_num": pr["page_num"], "grid": biggest})

    if not page_tables:
        return []

    merged = list(page_tables[0]["grid"])
    header_row = page_tables[0]["grid"][0] if page_tables[0]["grid"] else []

    for pt in page_tables[1:]:
        grid = pt["grid"]
        if not grid:
            continue

        first_row = grid[0]
        if _rows_similar(header_row, first_row):
            print(f"  [MERGE] Page {pt['page_num']}: skipping repeated header row")
            merged.extend(grid[1:])
        else:
            merged.extend(grid)

    print(f"  [MERGE] Final merged grid: {len(merged)} rows x {len(merged[0]) if merged else 0} cols")
    return merged


def _rows_similar(row_a: list[str], row_b: list[str], threshold: float = 0.6) -> bool:
    """Check if two rows are similar enough to be considered the same header."""
    if not row_a or not row_b:
        return False
    min_len = min(len(row_a), len(row_b))
    if min_len == 0:
        return False
    matches = sum(
        1 for i in range(min_len)
        if row_a[i].strip().lower() == row_b[i].strip().lower() and row_a[i].strip()
    )
    non_empty = sum(1 for i in range(min_len) if row_a[i].strip() or row_b[i].strip())
    if non_empty == 0:
        return False
    return (matches / non_empty) >= threshold


# ══════════════════════════════════════════════════════════════════════════════
# STEP 5: Validate OCR grid
# ══════════════════════════════════════════════════════════════════════════════

def validate_grid(grid: list[list[str]]) -> dict:
    """Validate the OCR-extracted grid and report statistics."""
    if not grid:
        return {"valid": False, "error": "Empty grid"}

    num_rows = len(grid)
    num_cols = len(grid[0]) if grid else 0

    marker_counts = {}
    unknown_markers = set()
    empty_cells = 0
    total_body_cells = 0

    _SUBHEADER_PATTERNS = re.compile(
        r'^(week|visit|activity|procedure|assessment|day|period|epoch)$', re.IGNORECASE
    )

    for r in range(1, num_rows):
        row = grid[r]
        col0 = row[0].strip() if row else ""
        col1 = row[1].strip() if len(row) > 1 else ""
        if not col0 or _SUBHEADER_PATTERNS.match(col0) or _SUBHEADER_PATTERNS.match(col1):
            continue

        for c in range(1, num_cols):
            if c >= len(row):
                continue
            cell = row[c].strip()
            total_body_cells += 1
            if not cell:
                empty_cells += 1
            elif cell in ALLOWED_MARKERS:
                marker_counts[cell] = marker_counts.get(cell, 0) + 1
            else:
                normalized = cell.strip()
                if normalized.upper() in {m.upper() for m in ALLOWED_MARKERS}:
                    marker_counts[normalized] = marker_counts.get(normalized, 0) + 1
                else:
                    unknown_markers.add(cell)

    return {
        "valid": True,
        "rows": num_rows,
        "cols": num_cols,
        "body_cells": total_body_cells,
        "empty_cells": empty_cells,
        "marker_counts": marker_counts,
        "unknown_markers": list(unknown_markers),
        "header_row": grid[0] if grid else [],
        "activity_column": [grid[r][0] for r in range(num_rows)] if grid else [],
    }


# ══════════════════════════════════════════════════════════════════════════════
# STEP 6: Format grid as structured text for LLM
# ══════════════════════════════════════════════════════════════════════════════

def grid_to_text(grid: list[list[str]]) -> str:
    """Convert a 2D grid to a structured text representation for the LLM."""
    if not grid:
        return "(empty grid)"

    lines = []
    lines.append(f"TABLE DIMENSIONS: {len(grid)} rows x {len(grid[0])} columns")
    lines.append("")

    lines.append("HEADER ROW (row 0):")
    lines.append(" | ".join(f"[col{c}] {grid[0][c]}" for c in range(len(grid[0]))))
    lines.append("")

    lines.append("DATA ROWS:")
    for r in range(1, len(grid)):
        row = grid[r]
        cells = []
        for c in range(len(row)):
            cell_val = row[c].strip()
            cells.append(f"[col{c}] {cell_val if cell_val else '(empty)'}")
        lines.append(f"  Row {r}: {' | '.join(cells)}")

    return "\n".join(lines)


# ══════════════════════════════════════════════════════════════════════════════
# STEP 7: Claude Opus LLM — normalize OCR grid → Revised USDM JSON
# ══════════════════════════════════════════════════════════════════════════════

OPUS_LLM_SYSTEM_PROMPT = """You are an expert clinical protocol analyst. You will receive a structured OCR-extracted table grid from a Schedule of Assessments (SOA) / Schedule of Events (SOE) from a clinical trial protocol.

The grid has been extracted by pdfplumber (native PDF vector parser) and cross-checked by Claude Vision. Your job is to:
1. Interpret the header row to identify visit/encounter columns and their timing (Week -2, Day 1, Week 2, etc.)
2. Interpret each body row as an activity/procedure
3. For each cell, determine the EXACT marker present:
   - "X", "x", "✓", "•" = scheduled (record as "X")
   - "P" = partially scheduled or conditional (record as "P")
   - "Xa", "Xb", "Xc", "Xd", "Xe" = scheduled with footnote reference (record the exact marker)
   - "240 min", "3 to 14 days", or any other specific text = record EXACTLY as printed
   - Empty or blank = not scheduled
4. Normalize visit headers into consistent labels
5. Clearly differentiate CATEGORY/SECTION HEADERS from actual leaf activities
6. Capture ALL footnotes verbatim
7. Output the result as USDM-compliant JSON in the REVISED format below

CRITICAL DISTINCTION — CATEGORIES vs ACTIVITIES:
- CATEGORY rows are bold section headers that GROUP activities (e.g. "Clinical Assessments", "Laboratory Tests", "Efficacy Assessments", "Safety Assessments"). They typically have NO markers (X/P) in any visit column. They serve as organizational groupings.
- ACTIVITY rows are the actual procedures/assessments that have markers in visit columns. These are the leaf-level items.
- If a row has markers in ANY visit column, it is an ACTIVITY, not a category.
- If a row has NO markers in any column and appears to be a grouping label, it is a CATEGORY.
- Categories get childIds listing their child Activity IDs. Activities have empty childIds.

Output ONLY valid JSON — no markdown, no explanation, no code fences.

The JSON structure MUST follow this REVISED USDM format exactly:
{
  "studyDesign": {
    "id": "StudyDesign_1",
    "name": "<protocol/study identifier>",
    "label": "<SOA table title>",
    "description": "<brief description>",
    "encounters": [
      {
        "id": "Encounter_<N>",
        "extensionAttributes": [],
        "name": "<combined visit+timing label, e.g. Visit 1 Week -2, Screening Days -28 to -2>",
        "label": "<same as name: combined visit+timing label>",
        "description": "<timing detail, e.g. Week -2, Day 1, Days -28 to -2>",
        "type": {
          "id": "Code_<N>",
          "extensionAttributes": [],
          "code": "C25716",
          "codeSystem": "http://www.cdisc.org",
          "codeSystemVersion": "2024-09-27",
          "decode": "Visit",
          "instanceType": "Code"
        },
        "previousId": "<id of previous Encounter or null>",
        "nextId": "<id of next Encounter or null>",
        "scheduledAtId": "<Timing_N or null>",
        "environmentalSettings": [
          {
            "id": "Code_<N>",
            "extensionAttributes": [],
            "code": "C51282",
            "codeSystem": "http://www.cdisc.org",
            "codeSystemVersion": "2024-09-27",
            "decode": "Clinic",
            "instanceType": "Code"
          }
        ],
        "contactModes": [
          {
            "id": "Code_<N>",
            "extensionAttributes": [],
            "code": "C175574",
            "codeSystem": "http://www.cdisc.org",
            "codeSystemVersion": "2024-09-27",
            "decode": "In Person",
            "instanceType": "Code"
          }
        ],
        "transitionStartRule": null,
        "transitionEndRule": null,
        "notes": [],
        "instanceType": "Encounter"
      }
    ],
    "activities": [
      {
        "id": "Activity_<N>",
        "extensionAttributes": [],
        "name": "<exact activity name from OCR>",
        "label": "<activity label>",
        "description": "<footnote text if this activity has a footnote reference, otherwise empty string>",
        "previousId": "<previous Activity id or null>",
        "nextId": "<next Activity id or null>",
        "childIds": ["<Activity IDs of children if this is a CATEGORY, empty array if leaf activity>"],
        "definedProcedures": [],
        "biomedicalConceptIds": [],
        "bcCategoryIds": [],
        "bcSurrogateIds": [],
        "timelineId": null,
        "notes": [],
        "instanceType": "Activity"
      }
    ],
    "epochs": [
      {
        "id": "StudyEpoch_<N>",
        "extensionAttributes": [],
        "name": "<epoch name>",
        "label": "<epoch label>",
        "description": "<epoch description>",
        "type": {
          "id": "Code_<N>",
          "extensionAttributes": [],
          "code": "<C202487 for Screening, C101526 for Treatment, C202578 for Follow-Up>",
          "codeSystem": "http://www.cdisc.org",
          "codeSystemVersion": "2024-09-27",
          "decode": "<Screening Epoch, Treatment Epoch, or Follow-Up Epoch>",
          "instanceType": "Code"
        },
        "previousId": "<previous epoch id or null>",
        "nextId": "<next epoch id or null>",
        "notes": [],
        "instanceType": "StudyEpoch"
      }
    ],
    "scheduleTimelines": [
      {
        "id": "ScheduleTimeline_1",
        "extensionAttributes": [],
        "name": "Main Timeline",
        "label": "Main Timeline",
        "description": "Main schedule timeline for the study design.",
        "mainTimeline": true,
        "entryCondition": "Potential subject identified",
        "entryId": "<id of first ScheduledActivityInstance>",
        "exits": [
          {
            "id": "ScheduleTimelineExit_1",
            "extensionAttributes": [],
            "instanceType": "ScheduleTimelineExit"
          }
        ],
        "timings": [
          {
            "id": "Timing_<N>",
            "extensionAttributes": [],
            "name": "TIM<N>",
            "label": "<timing label>",
            "description": "<timing description>",
            "type": {
              "id": "Code_<N>",
              "extensionAttributes": [],
              "code": "<C201357 for Before, C201356 for After>",
              "codeSystem": "http://www.cdisc.org",
              "codeSystemVersion": "2024-09-27",
              "decode": "<Before or After>",
              "instanceType": "Code"
            },
            "value": "<ISO 8601 duration, e.g. P2W, P14D>",
            "valueLabel": "<human-readable, e.g. 2 weeks>",
            "relativeToFrom": {
              "id": "Code_<N>",
              "extensionAttributes": [],
              "code": "C201355",
              "codeSystem": "http://www.cdisc.org",
              "codeSystemVersion": "2024-09-27",
              "decode": "Start to Start",
              "instanceType": "Code"
            },
            "relativeFromScheduledInstanceId": "<from instance>",
            "relativeToScheduledInstanceId": "<to instance>",
            "windowLower": null,
            "windowUpper": null,
            "windowLabel": "",
            "instanceType": "Timing"
          }
        ],
        "instances": [
          {
            "id": "ScheduledActivityInstance_<N>",
            "extensionAttributes": [],
            "name": "<combined visit+timing, e.g. Visit 1 Week -2>",
            "label": "<same combined visit+timing, e.g. Visit 1 Week -2>",
            "description": "Procedure for SOA",
            "defaultConditionId": "<next instance id or null>",
            "epochId": "<StudyEpoch id>",
            "instanceType": "ScheduledActivityInstance",
            "timelineId": null,
            "timelineExitId": "<exit id if last, else null>",
            "activityIds": [
              "<Activity_N IDs (NOT names) of leaf activities that have ANY marker at this visit>"
            ],
            "activitydescription": [
              "<activity name(marker) for each activity in activityIds, e.g. Vital signs/Temperature(X), NPI-X(Xb), ADAS-Cog(P)>"
            ],
            "encounterId": "<Encounter id>"
          }
        ],
        "plannedDuration": null,
        "instanceType": "ScheduleTimeline"
      }
    ]
  },
  "footnotes": [
    "<verbatim footnote text>"
  ]
}

CRITICAL RULES — ALL ARE MANDATORY, NO EXCEPTIONS:

1. ACTIVITY IDS IN activityIds: The activityIds array in each ScheduledActivityInstance MUST contain Activity_N ID strings (e.g. "Activity_1", "Activity_5"), NOT activity names. Only include IDs of LEAF activities (not categories) that have a marker at that visit.

2. activitydescription FIELD: Each ScheduledActivityInstance MUST have an "activitydescription" array parallel to activityIds. For each Activity_N in activityIds, the corresponding entry in activitydescription is: "<full activity name>(<exact marker>)". Examples:
   - If Activity_11 is "Vital signs/Temperature" and the cell has "X" → "Vital signs/Temperature(X)"
   - If Activity_29 is "NPI-X" and the cell has "Xb" → "NPI-X(Xb)"
   - If Activity_26 is "ADAS-Cog" and the cell has "P" → "ADAS-Cog(P)"
   - If a cell has "240 min" → "Physical Exam(240 min)"

3. NAME AND LABEL FOR INSTANCES: Both "name" and "label" in ScheduledActivityInstance MUST be the combined visit label + timing label from the header rows. For example, if the header says "Visit 1" on the VISIT row and "Week -2" on the WEEK row, then name = "Visit 1 Week -2" and label = "Visit 1 Week -2". If the header says "Screening" and "Days -28 to -2", then name = "Screening Days -28 to -2" and label = "Screening Days -28 to -2". Same rule applies to Encounter name and label.

4. ZERO TRUNCATION: Every activity name MUST be the FULL verbatim name from column 0 of the grid. Never shorten, abbreviate, or paraphrase.

5. ZERO OMISSION: Every data row in the grid becomes an Activity. Even rows with no markers MUST appear in the activities array. Category rows also appear as Activities with childIds populated.

6. EVERY VISIT COLUMN: For each visit/encounter column, scan EVERY row. If the cell contains ANY non-empty value (X, P, Xa, Xb, 240 min, etc.), include that activity's ID in activityIds and its annotated description in activitydescription.

7. ACTIVITY COUNT VERIFICATION: Count the activities carefully. The number of entries in activityIds for each instance must match exactly the number of marked cells in that column. Double-check by counting.

8. CATEGORY HANDLING: Category/section header rows (bold grouping labels with no markers) become Activities with non-empty childIds. They are NOT included in any activityIds list. Only leaf activities appear in activityIds.

9. FOOTNOTES: Extract ALL footnotes/abbreviations/notes from the bottom of the SOA table. Each footnote must be captured VERBATIM as a separate string in the footnotes array. Include abbreviation definitions, marker explanations (X = ..., Xa = ..., P = ...), and any other notes.

10. ENCOUNTER NAMING: Encounter name and label must BOTH be the combined visit+timing string. For example: "Visit 1 Week -2", NOT just "Visit 1" or "V1".

11. Encounters linked via previousId/nextId. Activities linked via previousId/nextId.
12. Infer epochs from column groupings (Screening, Treatment, Follow-Up).
13. Use ISO 8601 durations for timings.
14. Output raw JSON only. No markdown, no code fences, no explanation.
15. PRESERVE EVERY DETAIL: Full stops, special characters, parentheses, subscripts — capture everything exactly as it appears."""


def call_opus_llm_for_usdm(grid_text: str, validation_info: dict) -> dict:
    """Send the OCR grid text to Claude Opus LLM for normalization into revised USDM JSON."""
    client = get_bedrock()

    num_rows = validation_info.get('rows', '?')
    num_cols = validation_info.get('cols', '?')
    marker_counts = validation_info.get('marker_counts', {})
    total_markers = sum(marker_counts.values()) if marker_counts else '?'

    user_message = (
        "Below is the COMPLETE table grid from a clinical trial protocol's "
        "Schedule of Assessments (SOA). It was extracted by pdfplumber (native PDF parser) "
        "and cross-checked by Claude Vision.\n\n"
        f"GRID DIMENSIONS: {num_rows} rows x {num_cols} columns\n"
        f"TOTAL MARKERS IN GRID: {total_markers} (X/P/Xa/Xb etc.)\n"
        f"MARKER BREAKDOWN: {json.dumps(marker_counts)}\n\n"
        "MANDATORY COMPLETENESS CHECKS before outputting JSON:\n"
        f"  1. Your `activities` array MUST contain entries for every data row "
        f"(one per data row, excluding header/sub-header rows). Categories AND leaf activities both.\n"
        f"  2. Your `encounters` array MUST contain exactly {num_cols - 1} entries "
        f"(one per visit column, excluding column 0).\n"
        f"  3. The total number of entries across ALL activityIds lists "
        f"MUST equal {total_markers} (matching the marker count above).\n"
        "  4. Each activityIds entry must be an Activity_N ID string.\n"
        "  5. Each activitydescription entry must be '<activity name>(<exact marker>)'.\n"
        "  6. The length of activityIds MUST equal the length of activitydescription for every instance.\n"
        "  7. Both name and label in ScheduledActivityInstance and Encounter must be the combined "
        "visit+timing string (e.g. 'Visit 1 Week -2').\n\n"
        f"OCR TABLE GRID:\n"
        f"{'=' * 80}\n"
        f"{grid_text}\n"
        f"{'=' * 80}\n\n"
        "Convert this grid into the REVISED USDM JSON format as specified in your instructions. "
        "Do not omit any activity, any visit, or any marker. "
        "Use Activity_N IDs in activityIds. Include activitydescription with marker annotations. "
        "Combine visit+timing into name and label fields."
    )

    body = json.dumps({
        "anthropic_version": "bedrock-2023-05-31",
        "max_tokens": 64000,
        "system": OPUS_LLM_SYSTEM_PROMPT,
        "messages": [{"role": "user", "content": user_message}],
    })

    print(f"\n[OPUS LLM] Sending OCR grid ({num_rows} rows x {num_cols} cols) to Claude Opus...")

    response = client.invoke_model(
        modelId=OPUS_MODEL_ID,
        contentType="application/json",
        accept="application/json",
        body=body,
    )

    result = json.loads(response["body"].read())
    raw_text = result["content"][0]["text"]

    # Strip markdown fences if present
    json_clean = re.sub(r'^```(?:json)?\s*', '', raw_text.strip())
    json_clean = re.sub(r'\s*```$', '', json_clean.strip())

    # If Opus prefixed with reasoning text, extract the JSON object by finding
    # the first top-level { ... } block
    if not json_clean.startswith("{"):
        start = json_clean.find("{")
        if start != -1:
            # Find the matching closing brace
            depth = 0
            end = -1
            for i, ch in enumerate(json_clean[start:], start):
                if ch == "{":
                    depth += 1
                elif ch == "}":
                    depth -= 1
                    if depth == 0:
                        end = i
                        break
            if end != -1:
                print("[OPUS LLM] Extracted JSON from within reasoning text.")
                json_clean = json_clean[start:end + 1]

    try:
        soa_json = json.loads(json_clean)
        print("[OPUS LLM] JSON parsed successfully.")
        return soa_json
    except json.JSONDecodeError as e:
        print(f"[OPUS LLM] JSON parse failed: {e}")
        print(f"[OPUS LLM] Raw response (first 500 chars):\n{raw_text[:500]}")
        return {"error": str(e), "raw_response": raw_text}


# ══════════════════════════════════════════════════════════════════════════════
# STEP 8: Generate README validation summary
# ══════════════════════════════════════════════════════════════════════════════

def generate_readme_summary(soa_json: dict, json_path: str) -> str:
    """Generate a longform markdown README from the revised USDM JSON (Opus format)."""
    sd = soa_json.get("studyDesign", {})
    encounters = sd.get("encounters", [])
    activities = sd.get("activities", [])
    timelines = sd.get("scheduleTimelines", [])
    epochs = sd.get("epochs", [])
    footnotes = soa_json.get("footnotes", [])

    act_lookup = {act["id"]: act for act in activities}
    epoch_lookup = {ep["id"]: ep for ep in epochs}

    enc_to_instance = {}
    for tl in timelines:
        for inst in tl.get("instances", []):
            enc_to_instance[inst.get("encounterId", "")] = inst

    leaf_activities = [a for a in activities if not a.get("childIds")]
    category_activities = [a for a in activities if a.get("childIds")]

    child_to_category = {}
    for act in category_activities:
        cat_name = act.get("name", "")
        for cid in act.get("childIds", []):
            child = act_lookup.get(cid)
            if child:
                child_to_category[child.get("id", cid)] = cat_name

    epoch_to_encounters = {}
    for enc in encounters:
        inst = enc_to_instance.get(enc["id"], {})
        epoch_to_encounters.setdefault(inst.get("epochId", ""), []).append(enc)

    lines = []
    study_name = sd.get("name", sd.get("label", "Unknown Study"))
    lines.append("# SOA Validation Summary (Opus Enhanced Pipeline)")
    lines.append(f"## {study_name}")
    lines.append("")
    lines.append(f"**Source file:** `{os.path.basename(json_path) if json_path else 'N/A'}`  ")
    lines.append(f"**Pipeline:** pdfplumber + Vision → Claude Opus → USDM JSON (Revised Format)  ")
    lines.append(f"**Model:** `{OPUS_MODEL_ID}`  ")
    lines.append(f"**Total Visits/Encounters:** {len(encounters)}  ")
    lines.append(f"**Total Activities:** {len(leaf_activities)} leaf + {len(category_activities)} categories = {len(activities)} total  ")
    lines.append(f"**Epochs:** {len(epochs)}  ")
    lines.append("")
    lines.append("---")
    lines.append("")

    if epochs:
        lines.append("## Study Epochs")
        lines.append("")
        for ep in epochs:
            enc_count = len(epoch_to_encounters.get(ep["id"], []))
            lines.append(f"### {ep.get('label', ep.get('name', ''))}")
            lines.append(f"- **Name:** {ep.get('name', '')}")
            lines.append(f"- **Description:** {ep.get('description', '-')}")
            lines.append(f"- **Visits in this epoch:** {enc_count}")
            lines.append("")

    lines.append("---")
    lines.append("")
    lines.append("## Visit-by-Visit Activity Listing")
    lines.append("")

    for enc in encounters:
        inst = enc_to_instance.get(enc["id"], {})
        epoch = epoch_lookup.get(inst.get("epochId", ""), {})
        epoch_label = epoch.get("label", epoch.get("name", "Unknown Epoch"))

        enc_label = enc.get("label", enc.get("name", ""))
        act_ids = inst.get("activityIds", [])
        act_descs = inst.get("activitydescription", [])

        lines.append(f"### {enc_label}")
        lines.append(f"**Epoch:** {epoch_label}  ")
        lines.append(f"**Activities scheduled ({len(act_ids)}):**  ")
        lines.append("")

        if act_descs:
            categorised = {}
            uncategorised = []
            for i, aid in enumerate(act_ids):
                desc = act_descs[i] if i < len(act_descs) else aid
                cat = child_to_category.get(aid)
                if cat:
                    categorised.setdefault(cat, []).append(desc)
                else:
                    uncategorised.append(desc)

            if categorised:
                for cat_name, cat_descs in categorised.items():
                    lines.append(f"**{cat_name}**")
                    for d in cat_descs:
                        lines.append(f"- {d}")
                    lines.append("")
                if uncategorised:
                    lines.append("**Other**")
                    for d in uncategorised:
                        lines.append(f"- {d}")
                    lines.append("")
            else:
                for d in act_descs:
                    lines.append(f"- {d}")
                lines.append("")
        elif act_ids:
            for aid in act_ids:
                act = act_lookup.get(aid, {})
                lines.append(f"- {aid}: {act.get('name', '?')}")
            lines.append("")
        else:
            lines.append("_No activities recorded for this visit._")
            lines.append("")

    lines.append("---")
    lines.append("")

    lines.append("## All Activities Reference")
    lines.append("")
    if category_activities:
        for cat in category_activities:
            lines.append(f"### {cat.get('name', '')}")
            for cid in cat.get("childIds", []):
                child = act_lookup.get(cid, {})
                lines.append(f"- **{cid}**: {child.get('name', '?')} — {child.get('description', '')}")
            lines.append("")
        categorised_ids = set()
        for cat in category_activities:
            categorised_ids.update(cat.get("childIds", []))
        uncategorised_leaves = [a for a in leaf_activities if a["id"] not in categorised_ids]
        if uncategorised_leaves:
            lines.append("### Uncategorised")
            for a in uncategorised_leaves:
                lines.append(f"- **{a['id']}**: {a.get('name', '?')} — {a.get('description', '')}")
            lines.append("")
    else:
        for a in leaf_activities:
            lines.append(f"- **{a['id']}**: {a.get('name', '?')} — {a.get('description', '')}")
        lines.append("")

    if footnotes:
        lines.append("---")
        lines.append("")
        lines.append("## Footnotes")
        lines.append("")
        for i, fn in enumerate(footnotes, 1):
            lines.append(f"{i}. {fn}")
        lines.append("")

    readme_content = "\n".join(lines)
    readme_path = json_path.replace(".json", "_README.md") if json_path else os.path.join(JSON_OUTPUT_DIR, "README.md")
    with open(readme_path, "w", encoding="utf-8") as f:
        f.write(readme_content)

    return readme_path


# ══════════════════════════════════════════════════════════════════════════════
# STEP 9: Save outputs
# ══════════════════════════════════════════════════════════════════════════════

def save_outputs(soa_json: dict, label: str, grid: list[list[str]] = None) -> tuple[str, str]:
    """Save JSON, README, and optionally the raw OCR grid."""
    os.makedirs(JSON_OUTPUT_DIR, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    safe_label = re.sub(r'[^\w\-]', '_', label)

    json_filename = f"opus_{safe_label}_{timestamp}.json"
    json_path = os.path.join(JSON_OUTPUT_DIR, json_filename)
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(soa_json, f, indent=2, ensure_ascii=False)
    print(f"\n[SAVE] JSON   → {json_path}")

    readme_path = generate_readme_summary(soa_json, json_path)
    print(f"[SAVE] README → {readme_path}")

    if grid:
        grid_filename = f"opus_{safe_label}_{timestamp}_ocr_grid.txt"
        grid_path = os.path.join(JSON_OUTPUT_DIR, grid_filename)
        with open(grid_path, "w", encoding="utf-8") as f:
            f.write(grid_to_text(grid))
        print(f"[SAVE] GRID   → {grid_path}")

    return json_path, readme_path


# ══════════════════════════════════════════════════════════════════════════════
# MAIN: Full Opus pipeline
# ══════════════════════════════════════════════════════════════════════════════

def run_opus_pipeline(pdf_path: str, label: str = None):
    """Execute the full Opus pipeline: PDF → SOA detect → images → pdfplumber+Vision → Opus LLM → Revised USDM JSON.

    Key features:
    - Uses Claude Opus (anthropic.claude-opus-4-6-v1)
    - activityIds contain Activity_N IDs (not names)
    - activitydescription field with marker annotations e.g. "Vital signs/Temperature(X)"
    - name/label combine visit + timing e.g. "Visit 1 Week -2"
    - description = "Procedure for SOA" on instances
    - Clear category vs leaf activity differentiation
    - Verbatim footnote capture
    """

    pdf_path = os.path.abspath(pdf_path)
    if not os.path.isfile(pdf_path):
        print(f"[ERROR] PDF file not found: {pdf_path}")
        sys.exit(1)

    pdf_basename = os.path.splitext(os.path.basename(pdf_path))[0]
    label = label or pdf_basename

    print(f"\n{'#' * 60}")
    print(f"  OPUS SOA EXTRACTION PIPELINE")
    print(f"  Model: {OPUS_MODEL_ID}")
    print(f"  PDF  : {pdf_path}")
    print(f"  Label: {label}")
    print(f"{'#' * 60}")

    # ── Step 1: Detect SOA pages ──
    print(f"\n{'=' * 60}")
    print("STEP 1: Detecting SOA pages in PDF")
    print(f"{'=' * 60}")
    soa_pages = find_soa_pages(pdf_path)
    if not soa_pages:
        print("[ERROR] No SOA pages detected in this PDF.")
        sys.exit(1)
    print(f"  Found {len(soa_pages)} SOA page(s): {soa_pages}")

    # ── Step 2: Render pages to images ──
    print(f"\n{'=' * 60}")
    print("STEP 2: Rendering SOA pages to images")
    print(f"{'=' * 60}")
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    image_save_dir = os.path.join(IMAGE_OUTPUT_DIR, f"opus_{pdf_basename}_{timestamp}")
    os.makedirs(image_save_dir, exist_ok=True)

    images = render_pdf_pages(pdf_path, soa_pages, resolution=200, save_dir=image_save_dir)
    if not images:
        print("[ERROR] Failed to render PDF pages to images.")
        sys.exit(1)
    print(f"  Rendered {len(images)} image(s). Saved to: {image_save_dir}")

    # ── Step 3: pdfplumber + Vision extraction ──
    print(f"\n{'=' * 60}")
    print("STEP 3: pdfplumber native extraction + Claude Vision cross-check")
    print(f"{'=' * 60}")
    page_results = extract_all_tables_from_pages(pdf_path, images)

    # ── Step 4: Merge grids ──
    print(f"\n{'=' * 60}")
    print("STEP 4: Merging multi-page tables")
    print(f"{'=' * 60}")
    merged_grid = merge_table_grids(page_results)

    if not merged_grid:
        print("[ERROR] No tables found in any page. Exiting.")
        sys.exit(1)

    # ── Step 5: Validate ──
    print(f"\n{'=' * 60}")
    print("STEP 5: Validating OCR grid")
    print(f"{'=' * 60}")
    validation = validate_grid(merged_grid)
    print(f"  Rows: {validation['rows']}")
    print(f"  Cols: {validation['cols']}")
    print(f"  Body cells: {validation['body_cells']}")
    print(f"  Empty cells: {validation['empty_cells']}")
    print(f"  Marker counts: {validation['marker_counts']}")
    if validation['unknown_markers']:
        print(f"  ⚠ Unknown markers: {validation['unknown_markers']}")

    # ── Step 6: Format grid as text ──
    grid_text = grid_to_text(merged_grid)

    # ── Step 7: Opus LLM normalization ──
    print(f"\n{'=' * 60}")
    print("STEP 6: Claude Opus — normalizing OCR grid → Revised USDM JSON")
    print(f"{'=' * 60}")
    soa_json = call_opus_llm_for_usdm(grid_text, validation)

    if "error" in soa_json:
        print(f"\n[ERROR] Opus LLM extraction failed: {soa_json['error']}")
        sys.exit(1)

    # ── Summary ──
    sd = soa_json.get("studyDesign", {})
    encounters = sd.get("encounters", [])
    activities = sd.get("activities", [])
    timelines = sd.get("scheduleTimelines", [])
    all_instances = [inst for tl in timelines for inst in tl.get("instances", [])]
    leaf_acts = [a for a in activities if not a.get("childIds")]
    cat_acts = [a for a in activities if a.get("childIds")]

    # Verify activityIds use Activity_N format
    id_format_ok = True
    for inst in all_instances:
        for aid in inst.get("activityIds", []):
            if not aid.startswith("Activity_"):
                id_format_ok = False
                break

    # Verify activitydescription exists and matches length
    desc_ok = True
    for inst in all_instances:
        aids = inst.get("activityIds", [])
        descs = inst.get("activitydescription", [])
        if len(aids) != len(descs):
            desc_ok = False
            break

    print(f"\n{'=' * 60}")
    print("EXTRACTION SUMMARY (OPUS)")
    print(f"{'=' * 60}")
    print(f"  Study         : {sd.get('name', 'N/A')}")
    print(f"  Encounters    : {len(encounters)}")
    print(f"  Activities    : {len(leaf_acts)} leaf + {len(cat_acts)} categories = {len(activities)} total")
    print(f"  Instances     : {len(all_instances)}")
    print(f"  Epochs        : {len(sd.get('epochs', []))}")
    print(f"  Footnotes     : {len(soa_json.get('footnotes', []))}")
    print(f"  activityIds format OK : {id_format_ok}")
    print(f"  activitydescription OK: {desc_ok}")

    if not id_format_ok:
        print("  ⚠ WARNING: Some activityIds do not use Activity_N format!")
    if not desc_ok:
        print("  ⚠ WARNING: activitydescription length mismatch with activityIds!")

    # ── Step 8: Save ──
    print(f"\n{'=' * 60}")
    print("STEP 7: Saving outputs")
    print(f"{'=' * 60}")
    json_path, readme_path = save_outputs(soa_json, label, merged_grid)

    print(f"\n{'=' * 60}")
    print("DONE (OPUS PIPELINE)")
    print(f"{'=' * 60}")
    print(f"  JSON   : {json_path}")
    print(f"  README : {readme_path}")
    print(f"  Images : {image_save_dir}")

    return json_path, readme_path


def main():
    parser = argparse.ArgumentParser(
        description="Opus SOA Extraction: PDF → pdfplumber+Vision → Claude Opus → Revised USDM JSON"
    )
    parser.add_argument(
        "pdf",
        help="Path to the clinical trial protocol PDF file.",
    )
    parser.add_argument(
        "--label", "-l",
        default=None,
        help="Label for the output filename (defaults to PDF filename).",
    )
    args = parser.parse_args()

    # Resolve relative paths from backend dir
    pdf_path = args.pdf
    if not Path(pdf_path).is_absolute():
        pdf_path = str(Path(__file__).parent / pdf_path)

    run_opus_pipeline(pdf_path, args.label)


if __name__ == "__main__":
    main()
