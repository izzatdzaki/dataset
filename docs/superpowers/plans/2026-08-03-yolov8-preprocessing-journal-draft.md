# YOLOv8 Preprocessing Journal Draft Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Produce a traceable English journal draft in Markdown and DOCX, based on the supplied template and the six existing YOLOv8 preprocessing experiments.

**Architecture:** Build a validated evidence snapshot from the original Ultralytics CSV artifacts, author the manuscript against a verified reference ledger, and generate the editable DOCX from the Markdown source while preserving the template's headers and page setup. Automated checks prevent task confusion, unsupported numerical claims, validation/test mislabeling, omission of the leakage disclosure, and accidental inclusion of YOLO26.

**Tech Stack:** Python 3.12 standard library, `python-docx`, Markdown, OOXML/DOCX, Ultralytics training CSV artifacts, existing PNG/JPEG figures.

## Global Constraints

- The manuscript is in English and describes YOLOv8 object detection, not instance segmentation.
- The six scenarios are `baseline`, `lee`, `bilateral`, `closing`, `lee_bilateral`, and `full`.
- The evidence source is the existing validation output under `runs/detect/runs_yolov8/`.
- The historical split is 173 train, 37 validation, and 39 test images.
- Validation metrics must never be labeled as test performance.
- The historical source leakage must be disclosed in the abstract, discussion, and conclusion.
- The paper must not claim unbiased patient-level or source-level generalization.
- YOLO26 results are outside the scope of this manuscript.
- The main result is best validation mAP50-95 of 0.8645 for `full` versus 0.8448 for `baseline`, a difference of 0.0197 or 1.97 percentage points.
- Existing user changes and staged files outside the listed task files must remain untouched.

---

### Task 1: Build and Validate the Experiment Evidence Snapshot

**Files:**
- Create: `scripts/build_journal_evidence.py`
- Create: `tests/test_build_journal_evidence.py`
- Create: `docs/journal_work/yolov8_preprocessing_evidence.csv`
- Create: `docs/journal_work/yolov8_preprocessing_evidence.json`

**Interfaces:**
- Consumes: six `results.csv` and `args.yaml` files under `runs/detect/runs_yolov8/`.
- Produces: `build_evidence(workspace: Path) -> dict[str, object]` and normalized CSV/JSON evidence used by Tasks 3–5.

- [ ] **Step 1: Write tests for scenario discovery and metric extraction**

```python
from pathlib import Path
from scripts.build_journal_evidence import build_evidence


def test_build_evidence_extracts_six_detection_scenarios():
    evidence = build_evidence(Path(__file__).resolve().parents[1])
    assert set(evidence["scenarios"]) == {
        "baseline", "lee", "bilateral", "closing",
        "lee_bilateral", "full",
    }
    assert evidence["scenarios"]["full"]["best"]["map50_95"] == 0.8645
    assert evidence["scenarios"]["baseline"]["best"]["map50_95"] == 0.8448
    assert evidence["full_minus_baseline_points"] == 1.97


def test_evidence_is_detection_and_validation_only():
    evidence = build_evidence(Path(__file__).resolve().parents[1])
    assert evidence["task"] == "detect"
    assert evidence["evaluation_split"] == "validation"
    assert evidence["split_images"] == {"train": 173, "val": 37, "test": 39}
```

- [ ] **Step 2: Run the evidence tests and confirm they fail before implementation**

Run:

```bash
.venv/bin/python -m unittest tests.test_build_journal_evidence -v
```

Expected: import failure for `scripts.build_journal_evidence`.

- [ ] **Step 3: Implement the evidence builder**

Implement these functions:

```python
RUNS = {
    "baseline": "baseline_miom_fetal_cpu_100e",
    "lee": "lee_miom_fetal_cpu_100e",
    "bilateral": "bilateral_miom_fetal_cpu_100e",
    "closing": "closing_miom_fetal_cpu_100e",
    "lee_bilateral": "lee_bilateral_miom_fetal_cpu_100e",
    "full": "full_miom_fetal_cpu_100e-2",
}


def read_args(path: Path) -> dict[str, str]:
    """Read top-level scalar values required from an Ultralytics args.yaml."""


def read_results(path: Path) -> list[dict[str, str]]:
    """Read Ultralytics results and require precision(B), recall(B), mAP50(B), and mAP50-95(B)."""


def summarize_scenario(run_dir: Path) -> dict[str, object]:
    """Return final-epoch and best-mAP50-95 validation summaries."""


def audit_source_split(dataset_root: Path) -> dict[str, int]:
    """Group `.rf.<hash>` variants by source and count cross-split and exact-SHA leakage."""


def build_evidence(workspace: Path) -> dict[str, object]:
    """Return the complete normalized evidence dictionary."""
```

The JSON must include the measured leakage counts: 87 reconstructed sources,
51 leaking sources, 42 sources in two splits, 9 sources in three splits, and
exact-SHA overlaps of 2 train/validation, 6 train/test, and 2 validation/test.

- [ ] **Step 4: Generate the normalized evidence artifacts**

Run:

```bash
.venv/bin/python scripts/build_journal_evidence.py \
  --workspace /home/aran/dataset \
  --output-csv docs/journal_work/yolov8_preprocessing_evidence.csv \
  --output-json docs/journal_work/yolov8_preprocessing_evidence.json
```

Expected: six scenario rows plus a JSON evidence object with configuration,
metrics, and leakage audit.

- [ ] **Step 5: Run the tests and inspect the generated values**

Run:

```bash
.venv/bin/python -m unittest tests.test_build_journal_evidence -v
.venv/bin/python -m json.tool docs/journal_work/yolov8_preprocessing_evidence.json
```

Expected: all tests pass and the JSON matches
`docs/rekap_hasil_perbandingan_eksperimen.md`.

- [ ] **Step 6: Commit only Task 1 files**

```bash
git add scripts/build_journal_evidence.py \
  tests/test_build_journal_evidence.py \
  docs/journal_work/yolov8_preprocessing_evidence.csv \
  docs/journal_work/yolov8_preprocessing_evidence.json
git commit -m "Add validated evidence snapshot for journal"
```

---

### Task 2: Create a Verified Scientific Reference Ledger

**Files:**
- Create: `docs/journal_work/reference_ledger.md`
- Create: `tests/test_reference_ledger.py`

**Interfaces:**
- Consumes: primary papers, official bibliographic records, and authoritative medical sources.
- Produces: a numbered ledger of at least 15 references with title, authors, year, venue, DOI or stable URL, and intended manuscript claim.

- [ ] **Step 1: Write validation tests for the ledger**

```python
from pathlib import Path
import re


def test_reference_ledger_has_required_coverage():
    text = Path("docs/journal_work/reference_ledger.md").read_text()
    assert len(re.findall(r"^## \\[\\d+\\]", text, flags=re.MULTILINE)) >= 15
    for topic in (
        "uterine fibroid", "ultrasound", "speckle", "Lee filter",
        "bilateral filter", "morphological", "YOLO", "COCO",
    ):
        assert topic.lower() in text.lower()


def test_every_reference_has_a_stable_identifier():
    text = Path("docs/journal_work/reference_ledger.md").read_text()
    blocks = re.split(r"(?=^## \\[\\d+\\])", text, flags=re.MULTILINE)[1:]
    assert all(("doi.org/" in block.lower() or "https://" in block.lower()) for block in blocks)
```

- [ ] **Step 2: Run the tests and confirm they fail because the ledger is absent**

Run:

```bash
.venv/bin/python -m unittest tests.test_reference_ledger -v
```

Expected: file-not-found failure.

- [ ] **Step 3: Research and record authoritative sources**

Use primary papers and official bibliographic pages for:

- uterine fibroid prevalence and clinical relevance;
- ultrasound as a first-line imaging modality;
- ultrasound speckle noise;
- Lee local-statistics filtering;
- bilateral filtering;
- mathematical morphology and closing;
- the original YOLO method and official Ultralytics YOLOv8 implementation;
- COCO-style mAP50 and mAP50-95 evaluation;
- medical-image object detection and CAD limitations.

Each ledger entry must contain:

```markdown
## [1] Short topic label
- Citation: Complete bibliographic citation.
- Stable link: https://doi.org/... or authoritative URL
- Supports: Exact manuscript claim supported by this source.
- Checked: 2026-08-03
```

- [ ] **Step 4: Run ledger validation**

Run:

```bash
.venv/bin/python -m unittest tests.test_reference_ledger -v
```

Expected: all coverage and stable-identifier checks pass.

- [ ] **Step 5: Commit only Task 2 files**

```bash
git add docs/journal_work/reference_ledger.md tests/test_reference_ledger.py
git commit -m "Add verified reference ledger for journal"
```

---

### Task 3: Author and Validate the English Markdown Manuscript

**Files:**
- Create: `docs/journal_draft/yolov8_preprocessing_fibroid_detection.md`
- Create: `tests/test_journal_manuscript.py`

**Interfaces:**
- Consumes: evidence JSON from Task 1, reference ledger from Task 2, and approved design.
- Produces: the canonical English manuscript source consumed by the DOCX renderer in Task 4.

- [ ] **Step 1: Write manuscript-content tests**

```python
from pathlib import Path


def manuscript() -> str:
    return Path(
        "docs/journal_draft/yolov8_preprocessing_fibroid_detection.md"
    ).read_text()


def test_required_sections_and_claims():
    text = manuscript()
    for heading in (
        "# Effect of Image Preprocessing",
        "## Abstract", "## Introduction", "## Method",
        "## Results and Discussion", "## Conclusion", "## References",
    ):
        assert heading in text
    for value in ("0.8645", "0.8448", "1.97 percentage points"):
        assert value in text


def test_scope_and_leakage_disclosure():
    text = manuscript().lower()
    assert "object detection" in text
    assert "source leakage" in text
    assert text.count("source leakage") >= 3
    assert "yolo26" not in text
    assert "instance segmentation" not in text
    assert "test map" not in text
```

- [ ] **Step 2: Run tests and confirm they fail because the manuscript is absent**

Run:

```bash
.venv/bin/python -m unittest tests.test_journal_manuscript -v
```

Expected: file-not-found failure.

- [ ] **Step 3: Write the complete English manuscript**

Write:

- title and unchanged author/affiliation placeholders;
- one-paragraph abstract with preliminary-result wording and leakage disclosure;
- six keywords;
- Introduction with numbered citations;
- Method with dataset, preprocessing, training configuration, and metric equations;
- Results and Discussion with final-epoch and best-validation tables;
- Conclusion with bounded claims and required rerun;
- at least 15 numbered references matching the ledger.

Embed the existing figures using these exact Markdown paths:

```markdown
![Preprocessing stages](../figures/fig2_preprocessing_miom10/fig2_preprocessing_composite.png)
![Baseline and full detections](../figures/fig4_detection_baseline_vs_full/fig4_baseline_vs_full_composite.png)
![Validation mAP50-95 curves](../figures/fig6_map50_95_all_scenarios/fig6_map50_95_all_scenarios.png)
```

- [ ] **Step 4: Cross-check every manuscript number against evidence JSON**

Add a test that extracts every four-decimal experimental metric from the
Results section and requires it to occur in
`docs/journal_work/yolov8_preprocessing_evidence.json`, except the derived
`0.0197`.

- [ ] **Step 5: Run all manuscript and evidence tests**

Run:

```bash
.venv/bin/python -m unittest \
  tests.test_build_journal_evidence \
  tests.test_reference_ledger \
  tests.test_journal_manuscript -v
```

Expected: all tests pass.

- [ ] **Step 6: Commit only Task 3 files**

```bash
git add docs/journal_draft/yolov8_preprocessing_fibroid_detection.md \
  tests/test_journal_manuscript.py
git commit -m "Draft YOLOv8 preprocessing journal manuscript"
```

---

### Task 4: Generate the Editable DOCX from the Approved Template

**Files:**
- Create: `scripts/render_journal_docx.py`
- Create: `tests/test_render_journal_docx.py`
- Create: `docs/journal_draft/YOLOv8_Preprocessing_Fibroid_Detection_Draft.docx`
- Read: `docs/Paper Template General.docx`

**Interfaces:**
- Consumes: canonical Markdown manuscript, supplied template DOCX, and three existing figures.
- Produces: `render_docx(template: Path, manuscript: Path, output: Path) -> None`.

- [ ] **Step 1: Install the single document-generation dependency**

Run:

```bash
.venv/bin/pip install python-docx
```

Expected: `python-docx` imports successfully in `.venv`.

- [ ] **Step 2: Write DOCX structure tests**

```python
from pathlib import Path
from docx import Document


def test_generated_docx_structure():
    path = Path(
        "docs/journal_draft/YOLOv8_Preprocessing_Fibroid_Detection_Draft.docx"
    )
    doc = Document(path)
    text = "\\n".join(p.text for p in doc.paragraphs)
    assert "Effect of Image Preprocessing" in text
    assert "Results and Discussion" in text
    assert "source leakage" in text.lower()
    assert len(doc.tables) >= 5
    assert len(doc.inline_shapes) >= 3
```

- [ ] **Step 3: Run the DOCX test and confirm it fails because output is absent**

Run:

```bash
.venv/bin/python -m unittest tests.test_render_journal_docx -v
```

Expected: package or file-not-found failure before implementation.

- [ ] **Step 4: Implement the Markdown-to-template renderer**

Implement:

```python
def clear_document_body(document: Document) -> None:
    """Remove template sample content while preserving section properties and headers."""


def parse_blocks(markdown_text: str) -> list[dict[str, object]]:
    """Parse headings, paragraphs, pipe tables, numbered references, and image blocks."""


def apply_template_typography(document: Document) -> None:
    """Set body to Times New Roman 12, title/authors to Arial, and one-column section layout."""


def add_table(document: Document, rows: list[list[str]], caption: str) -> None:
    """Add a caption above a grid table and repeat the header row."""


def add_figure(document: Document, image_path: Path, caption: str) -> None:
    """Insert a centered image within margins and place a self-contained caption below it."""


def render_docx(template: Path, manuscript: Path, output: Path) -> None:
    """Render the canonical manuscript into a copy of the journal template."""
```

Preserve the template's headers and section/page settings. Remove sample paper
content and sample references. Leave author metadata as explicit template
placeholders.

- [ ] **Step 5: Generate the DOCX**

Run:

```bash
.venv/bin/python scripts/render_journal_docx.py \
  --template "docs/Paper Template General.docx" \
  --manuscript docs/journal_draft/yolov8_preprocessing_fibroid_detection.md \
  --output docs/journal_draft/YOLOv8_Preprocessing_Fibroid_Detection_Draft.docx
```

Expected: an editable DOCX with at least five tables and three figures.

- [ ] **Step 6: Validate DOCX packaging and content**

Run:

```bash
unzip -t docs/journal_draft/YOLOv8_Preprocessing_Fibroid_Detection_Draft.docx
.venv/bin/python -m unittest tests.test_render_journal_docx -v
```

Expected: no ZIP/OOXML errors and all document-structure checks pass.

- [ ] **Step 7: Commit only Task 4 files**

```bash
git add scripts/render_journal_docx.py \
  tests/test_render_journal_docx.py \
  docs/journal_draft/YOLOv8_Preprocessing_Fibroid_Detection_Draft.docx
git commit -m "Generate journal draft from supplied DOCX template"
```

---

### Task 5: Perform Final Scientific and Deliverable Verification

**Files:**
- Modify only if verification finds a defect:
  - `docs/journal_draft/yolov8_preprocessing_fibroid_detection.md`
  - `docs/journal_draft/YOLOv8_Preprocessing_Fibroid_Detection_Draft.docx`
  - associated tests or renderer

**Interfaces:**
- Consumes: all prior deliverables.
- Produces: a verified Markdown/DOCX pair ready for user review.

- [ ] **Step 1: Run the complete test suite**

Run:

```bash
.venv/bin/python -m unittest \
  tests.test_build_journal_evidence \
  tests.test_reference_ledger \
  tests.test_journal_manuscript \
  tests.test_render_journal_docx -v
```

Expected: zero failures and zero errors.

- [ ] **Step 2: Verify every source artifact and deliverable exists**

Run:

```bash
test -f docs/journal_work/yolov8_preprocessing_evidence.json
test -f docs/journal_work/reference_ledger.md
test -f docs/journal_draft/yolov8_preprocessing_fibroid_detection.md
test -f docs/journal_draft/YOLOv8_Preprocessing_Fibroid_Detection_Draft.docx
unzip -t docs/journal_draft/YOLOv8_Preprocessing_Fibroid_Detection_Draft.docx
```

Expected: all commands exit successfully.

- [ ] **Step 3: Search for prohibited or misleading claims**

Run:

```bash
rg -n -i \
  'instance segmentation|YOLO26|test mAP|clinically validated|prevents overfitting|no leakage' \
  docs/journal_draft/yolov8_preprocessing_fibroid_detection.md
```

Expected: no matches.

- [ ] **Step 4: Verify Git scope**

Run:

```bash
git status --short
git log --oneline -5
```

Expected: pre-existing user files retain their prior status; only journal task
files appear in the task commits.

- [ ] **Step 5: Report the draft for user review**

Provide clickable paths to the Markdown and DOCX, identify the unchanged author
placeholders, summarize the leakage caveat, and state the fresh verification
results without claiming publication readiness.
