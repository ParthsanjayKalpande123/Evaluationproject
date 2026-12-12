# Evaluationproject

## Trustworthy AI Assessment — Document Ingestion

Phase 01 provides scanned-answer-sheet ingestion and question-wise OCR extraction.
It does not allocate marks or generate grades.

## Setup

Use Python 3.10 or newer:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

The ingestion client calls the Google Cloud Vision `images:annotate` endpoint
over HTTPS, one rendered page at a time, using `DOCUMENT_TEXT_DETECTION`.
Enable the Vision API and billing/quota in the Google Cloud project associated
with the API key.

Set `GOOGLE_API_KEY` in the process environment or in the ignored local `.env`
file in the project root. The CLI loads `.env` without overriding a process
environment value. Use only the rotated key; the previous key was exposed in
earlier audit output and must not be reused. `.env` is ignored by Git. Do not
commit it, paste keys into chat, print them, or enable HTTP/debug logging that
could reveal request URLs.

For PowerShell, enter the replacement key without echoing it:

```powershell
$env:GOOGLE_API_KEY = Read-Host "Google Vision API key"
```

The input sheets contain student assessment data. Confirm institutional
authorization and applicable data-protection requirements before transmitting
scanned pages to Google Vision. The pipeline reads only `Student_Pdf`; it does
not send the marks CSV, names, or corrected PDFs.

Student scans, workbooks, marks, OCR outputs, and derived evaluation reports
are intentionally excluded from this repository. Supply authorized project
data locally; do not commit student records or generated student-specific
results.

## Run OCR

From the project root, add the `src` directory to `PYTHONPATH` for a direct
source checkout:

```powershell
$env:PYTHONPATH = "src"
python -m assessment_ingestion --student-id Student_1
```

Process all validated student PDFs:

```powershell
$env:PYTHONPATH = "src"
python -m assessment_ingestion --workers 4
```

Results are written to `data/processed/ocr/Student_N.json`. Reprocessing the
same student atomically replaces that student's result rather than appending
duplicate answer records. Original PDFs are opened read-only. Each result
contains the original page OCR text and word-level coordinates/confidences
alongside question-wise extracted and whitespace/Unicode-normalized text.
Normalization does not correct spelling or infer missing content. Oversized
rendered pages are automatically reduced in resolution to keep Vision inline
requests below their safe payload size; the actual PDF render DPI is retained
with each page record.

To resume an interrupted full run without repeating valid OCR requests:

```powershell
$env:PYTHONPATH = "src"
python -m assessment_ingestion --workers 4 --skip-existing
```

To process a single PDF or supported image outside the bundled `Student_Pdf`
mapping, supply a pseudonymous ID. It writes to a separate `external/` output
subdirectory so it does not overwrite a bundled-dataset result:

```powershell
$env:PYTHONPATH = "src"
python -m assessment_ingestion `
  --input-document "path\to\another-answer-sheet.pdf" `
  --student-id Student_999 `
  --question-file "path\to\question-catalog.json"
```

The ID must be a caller-assigned pseudonym, not a student's name or institutional
identifier. A question file can use the existing numbered text format or a
validated JSON catalog, for example:

```json
{
  "questions": [
    {"question_id": "Q1", "number": 1, "label": "1", "question_type": "short_answer"},
    {"question_id": "Q2(a)", "number": 2, "label": "2(a)", "question_type": "unknown"}
  ]
}
```

`question_id` must equal `Q` plus the catalog label; IDs and labels must be
unique. This custom-document path does not establish identity links to the
bundled marks dataset. The supplied catalog is needed to map OCR evidence to
question records; unsupported or ambiguous content remains available for
review rather than being inferred.

The output models in `assessment_ingestion.models` use Pydantic and are suitable
for later FastAPI request/response integration.

## Generalized document understanding (Phase 01.2)

The Phase 01.2 path reuses the OCR page/word records and adds page profiling,
geometry-based reading order, configurable marker patterns, evidence-scored
question boundaries, answer-type checks, unmapped segments, and standardized
JSON/TXT output. The existing OCR JSON and source PDF are read-only inputs.
JSON and TXT are atomically replaced per pseudonymous student ID, so reruns do
not append duplicate records. The generalized output stays in the ignored
`data/processed/` tree.

To exercise the generalized pipeline on the already OCR-processed
`Student_50` record, without making any Vision API calls:

```powershell
$env:PYTHONPATH = "src"
python -m assessment_ingestion `
  --student-id Student_50 `
  --enhance-from-ocr-json data/processed/ocr/Student_50.json `
  --compare-preprocessing
```

This verifies the selected OCR JSON's source hash against
`Dataset/Student_Pdf/Student_50.pdf`, reads the question catalog, profiles the
source pages, and writes
`data/processed/generalized/Student_50.json` and
`data/processed/generalized/Student_50.txt`. Do not run the full-cohort OCR
command to evaluate this phase.

The profile in `config/document_profiles.json` defines an automatic reading
order, section handling, configurable question-label expressions, and the
selected preprocessing variant. Original pixels remain the default. The
optional `--compare-preprocessing` operation records pixel statistics for
original, autocontrast, contrast, median-filtered, and thresholded versions of
the first page; variants are not sent to Vision and the measurements do not
show that any variant improves OCR. For a live OCR run, `--preprocessing-mode`
can explicitly select one of those variants. Deskew detection/correction,
automatic cropping, and robust rotation correction are not implemented.

Question boundaries use both configurable labels and evidence from question
metadata, location, Vision confidence, and sequence. Unmatched/weak markers
are preserved as unmapped regions for review. Reading-order reconstruction
uses word coordinates and a simple column estimate; it is heuristic, not a
layout model. Answer classification validates MCQ options and conservatively
recognizes structured, equation-like, short, and long text. A nonblank page
with no OCR words is flagged as unrepresented visual content, not asserted to
be a diagram. Handwriting, tables, equations, and diagrams are not claimed to
be reliably understood.

The extraction pipeline also records `mcq_layout_evidence` when isolated A-D
tokens align with numbered MCQ markers in a consistent vertical answer list.
Direct matches are separate, evidence-bearing candidates; they do not overwrite
the original OCR text or normalized answer. A choice inferred across a missing
number is marked `review_only` and must not be treated as an extracted answer.
This decoder is layout-specific and abstains when its geometry checks do not
qualify; it does not guarantee an accuracy threshold on other papers.

### Compare OCR and extraction accuracy

`scripts/compare_ocr_pipeline_accuracy.py` prints Character Accuracy, Word
Accuracy, Normalized Edit Similarity, sample count, and coverage for one
pseudonymous student. By default it compares the saved original Vision output
with the generalized assessment pipeline output and marks preprocessing as
not run unless an actual preprocessed OCR result is supplied:

```powershell
$env:PYTHONPATH = "src"
python .\scripts\compare_ocr_pipeline_accuracy.py --student-id Student_10
```

To include preprocessing, first run OCR on the same student with a selected
variant (this makes Google Vision API calls and requires `GOOGLE_API_KEY`):

```powershell
python -m assessment_ingestion `
  --student-id Student_10 `
  --output-dir data/processed/runs/student10-autocontrast `
  --preprocessing-mode autocontrast `
  --llm-mode off `
  --workers 1
```

Then pass that OCR JSON to the comparison script:

```powershell
python .\scripts\compare_ocr_pipeline_accuracy.py `
  --student-id Student_10 `
  --preprocessed-ocr-json data/processed/runs/student10-autocontrast/Student_10.json
```

The comparison uses the same non-empty, unique answer transcriptions from the
student's supplied workbook sheet for each method. Abstentions count as empty
predictions, confidence values are not treated as accuracy, and preprocessing
is never reported as evaluated unless an OCR output from that preprocessing
run is provided. Whole-document text scores are not the same as handwriting
recognition-only scores when segmentation or MCQ layout assignment changes.

`reports/phase012_benchmark_methodology.md` describes a human-verified
benchmark protocol and the blank annotation template. CER/WER, boundary
precision/recall/F1, assignment accuracy, MCQ accuracy, and review rates are
available in `assessment_ingestion.evaluation`. There is no verified
transcription or boundary ground truth in the supplied files, so no extraction
accuracy or improvement is reported. One student is a smoke test only and
cannot substantiate cross-layout generalization.

## Mapping and review behavior

Before OCR, the CLI validates a unique one-to-one mapping between PDF basenames
and `Student_ID` values in `Dataset/Teacher_manual_marks_Anonymized.csv`. It
does not read or emit `Student_Name`. The legacy IDs in `Student_MCQ.csv` and
`file.txt` are not used because they do not provide a verified join to the
current PDF names.

Question numbers are read from `Dataset/Question.txt`. OCR question markers
are detected from line-leading numbered labels near the left side of each
page; the Phase 01.2 path extends this to configurable hierarchical and
section-based labels, evidence-scored boundaries, and explicit unmapped
segments. Answers may span pages and multiple answers may share a page. Every
catalog question receives a record. Missing, low-confidence, unreadable, or
ambiguous segments carry review flags and are not silently repaired. The
renderer accepts PDFs plus PNG, JPEG, BMP, GIF, TIFF, and WebP images; the
dataset itself contains scanned PDFs.
Vision confidence is the provider's word-level signal; segmentation
confidence is a heuristic based on marker confidence and numbering sequence.
Neither is a calibrated probability that an answer is correct.

The Google Vision key present during the Phase 00 audit was exposed in tool
output. **Rotate/revoke that key before running live OCR.** This repository
does not claim that the key is valid, that Vision is enabled, or that OCR has
been tested against the handwriting. Live OCR quality must be measured against
verified human transcriptions before making accuracy claims.

## Isolated TrOCR comparison

`scripts/compare_trocr.py` runs Microsoft's
`microsoft/trocr-base-handwritten` model on answer-line image crops using the
word boxes in an existing OCR JSON. It writes a separate comparison JSON and
does not modify the original extraction or call Google Vision. TrOCR is a
line-level recognizer; because the crops use existing OCR word boxes, this
experiment does not recover content for which Vision produced no word box.
The model runs locally after its model files are downloaded from Hugging Face.

Use a separate Python environment so the existing ingestion environment and its
dependencies remain unchanged. Python 3.10 or newer is required:

```powershell
py -3.10 -m venv .venv-trocr
.\.venv-trocr\Scripts\Activate.ps1
python -m pip install torch transformers PyMuPDF Pillow
```

Run the single-student comparison:

```powershell
python scripts\compare_trocr.py `
  --student-id Student_10 `
  --ocr-json data\processed\runs\student10-fresh-ocr\Student_10.json `
  --source-document Dataset\Student_Pdf\Student_10.pdf `
  --output data\processed\runs\student10-trocr-comparison\Student_10.json
```

The result preserves each original answer and includes TrOCR's prediction per
line. The output is written separately under the ignored `data/processed/`
directory. Compare predictions against a verified transcription before
concluding that either model is more accurate; model confidence scores are not
directly comparable across providers. Do not upload student scans to external
services without institutional authorization.

To run TrOCR by itself on a PDF, without reading an OCR JSON or comparing with
Google Vision, run:

```bash
./.venv-trocr/Scripts/python.exe scripts/run_trocr.py \
  --input-pdf Dataset/Student_Pdf/Student_10.pdf \
  --output data/processed/runs/student10-trocr-only/Student_10.json \
  --device cpu
```

This standalone runner detects horizontal text-line crops from each rendered
page and sends those crops directly to TrOCR. The line segmentation is
heuristic, so review the output; this does not assign text to questions or
guarantee full-page recognition.

## Student OCR evaluation dashboard

The static frontend in `frontend/` displays the all-50 MCQ results before and
after the post-OCR layout decoder, including per-cohort coverage, selective
accuracy, all-item accuracy, abstentions, and Vision confidence. It also
compares whole-document transcription metrics and retains the detailed
Student 10 TrOCR-vs-Google Vision pilot and answer-level audit. TrOCR in that
individual comparison used line crops derived from existing Vision word boxes;
it is not the standalone full-page TrOCR run.

Build the private dashboard data snapshot and serve the frontend locally:

```powershell
python scripts\build_student_ocr_dashboard.py
python -m http.server 8000 --directory frontend --bind 127.0.0.1
```

Open `http://127.0.0.1:8000/`. The generated answer data is written to the
ignored `frontend/data/` directory; it is not added to source control. Serving
only the frontend directory on localhost keeps unrelated project files (such
as local environment configuration) out of the web server's document root.
The standalone `results.py` script prints the same before/after cohort tables:

```powershell
python results.py
```

The post-OCR step reuses saved Google Vision words and geometry, making no new
Vision or Gemini calls. Before the decoder, `E` counts non-empty baseline
answer predictions; after it, `E` counts direct A–D choices. Review-only
interpolation suggestions are excluded. Mean Vision confidence is unchanged
between phases and is not an accuracy measure.
To compare a different student, supply matching comparison JSON and select the
student's worksheet:

```powershell
python scripts\build_student_ocr_dashboard.py `
  --student-id Student_10 `
  --comparison-json data\processed\runs\student10-trocr-comparison\Student_10.json `
  --ground-truth-xlsx Dataset\Students_1_to_50_Extracted_Answers.xlsx `
  --output frontend\data\student10.json
```

The cohort panel reports the saved 50-student experiment, with development
students 1-10 and decoder-untuned students 11-50 shown separately. It is not an
external replication. The individual Student 10 TrOCR panel remains a
single-student pilot. The workbook contains transcription references rather
than independently adjudicated ground truth; uncertain or unavailable
answers are identified and excluded from the individual primary score.

## LLM-assisted OCR segmentation (Phase 01.3)

Gemini is an optional post-processor; Google Vision remains the OCR provider.
No LLM package dependency is required. Configure `GOOGLE_GEMINI_API_KEY`
(preferred), `GEMINI_API_KEY`, or reuse `GOOGLE_API_KEY` if that key is enabled
for the Gemini Developer API.
The current default model is `gemini-2.5-flash`; override it with `GEMINI_MODEL`.
The client uses the Gemini `generateContent` JSON response schema, a 45-second
timeout, and up to two retries for transport errors, rate limits, or server
errors. `GEMINI_TIMEOUT_SECONDS` and `GEMINI_MAX_RETRIES` can override those
limits. The API key is sent in the HTTP header and is never logged.

The prompt contains reconstructed OCR line text, page/line order, line-level
bounding boxes, aggregate provider confidence, detected candidate
labels, and the question-label/type catalog. It does not include the local student ID, source filename, answer key,
marks, or teacher annotations. OCR content itself can still contain identifying
information written on a page. Gemini receives only the selected student's
OCR content and minimal neighboring-page context. Use this mode only when
institutional policy and Google API data terms permit external processing.
API charges depend on model, input/output tokens, and current regional pricing;
check Google's pricing before use. Token counts and call counts are recorded in
the review report without logging answer content. A private local cache stores
only the model's evidence-ID assignments, not the OCR text, and is keyed by
model and input payload hash.

To run **only Student_50**, reuse the OCR JSON already created and make Gemini
requests for two-page batches:

```powershell
$env:PYTHONPATH = "src"
python -m assessment_ingestion `
  --student-id Student_50 `
  --enhance-from-ocr-json data/processed/ocr/Student_50.json `
  --llm-mode gemini `
  --llm-batch-pages 2
```

This does not call Vision again. If running a fresh, single-student OCR
pipeline instead, omit `--enhance-from-ocr-json`; Gemini mode still requires
`--student-id` and cannot be run against the whole cohort accidentally.
Generated files are under `data/processed/llm/Student_50/`:
`extracted_answers.txt`, `extracted_answers.json`, and
`extraction_review_report.json`. TXT contains only one `Q... - ...` answer per
line, or `[MISSING — REVIEW REQUIRED]`; review notes and page/evidence data are
kept in JSON. Re-running with unchanged OCR, model, and prompt reuses cached
assignments. Use `--llm-mode off` to produce the deterministic comparison
without Gemini.

Every LLM segment must partition reconstructed line IDs exactly once and use
an expected question label or `UNMAPPED`. Original word evidence IDs are then
expanded locally, preserving their exact text, coordinates, and confidences in
the output without sending per-word metadata to Gemini. A single bounded
validation retry is allowed; invalid or failed batches use the deterministic
line evidence assignment with review flags (or remain unmapped if no baseline
mapping exists), rather than being silently forced into a confident answer.
Uncertain or empty OCR pages do not create model requests. Invalid or failed batches remain
review evidence, never silently forced into an answer. Answer text is
reconstructed locally from referenced OCR tokens; the model cannot return
replacement student text. Question marker tokens remain traceable in
`source_evidence_ids` and raw page OCR but are removed from the answer string
when the marker matches its assigned question. LLM confidence is not treated
as calibrated; OCR confidence remains the provider's value. LLM structural
assignment still requires human review and does not validate correctness.

No manually verified transcription or boundary gold labels are available for
this student. The generated report therefore records processing/validation
signals only; no CER, WER, accuracy, or improvement claim is made. Compare
deterministic and Gemini output side-by-side and annotate a held-out,
multi-student benchmark before evaluating accuracy or claiming generalization.

## Tests

```powershell
$env:PYTHONPATH = "src"
python -m unittest discover -s tests -v
```

Tests use synthetic Vision responses and a representative local PDF for
rendering/mapping integration. They make no Vision API calls and do not
constitute a handwriting-accuracy evaluation.
