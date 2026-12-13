# Answer-Sheet OCR and Evaluation Research

## What is this project?

This project is a research prototype that reads scanned student answer sheets
and organizes the recognized writing by question. It helps a teacher review
answers; **it does not decide whether answers are correct, assign marks, or
give grades.**

## How it works

1. The program opens a scanned answer-sheet PDF.
2. It sends each page to **Google Cloud Vision**, which reads text from the
   image.
3. The program uses the text position on the page to work out which question
   each answer belongs to.
4. It saves the text and review warnings in files for a person to check.
5. We compare the saved text with the supplied answer-transcription workbook
   to study how well the different methods perform.

Handwriting can be difficult to read. Question matching can also be uncertain.
The results must be checked by a person before being used.

## Important: Google Vision and billing are required

To read **new scanned pages**, you need all three:

- A Google Cloud project with the **Cloud Vision API enabled**.
- An active billing account attached to that project.
- A working API key set as `GOOGLE_API_KEY`.

In Google Cloud, select or create a project, enable the Cloud Vision API,
attach a billing account, and create an API key for the project.

**Without the Vision API enabled, billing enabled, and a valid key, the
scan-to-text pipeline will not work.** Google may charge for use based on the
number of pages and its current pricing. Check
[Google Cloud Vision pricing](https://cloud.google.com/vision/pricing) before
processing a large set of pages.


## What we researched

- Built a pipeline to turn scanned answer sheets into question-by-question
  text.
- Tested a layout method that uses answer positions to identify multiple-choice
  (MCQ) choices.
- Compared the results against transcriptions in the supplied workbook.
- Tried alternative OCR methods and image adjustments on a small sample. They
  did not outperform the current approach, so they were not made the default.
- Recorded uncertain or missing text for human review instead of pretending
  the program is always sure.

### Results so far

The main comparison covers 1,579 answer texts from 50 students. 

| No. | Method / Processing Approach | Character Accuracy | Word Accuracy | Overall Text Similarity |
|:---:|---|---:|---:|---:|
| 1 | Original OCR with Basic Question-wise Matching | 52.41% | 25.20% | 60.15% |
| 2 | Updated Question-wise Matching without MCQ Layout Detection | 51.97% | 24.10% | 59.93% |
| **3** | **Main – Updated Question-wise Matching with MCQ Layout Detection** | **85.00%** | **87.06%** | **88.01%** |
| 4 | Updated Pipeline for Descriptive Answers Only | 82.11% | 84.72% | 85.61% |

**How to read the scores:** character agreement compares letters and
punctuation; word agreement compares words; overall similarity gives a
length-adjusted comparison of the full text. They are text-comparison measures,not the percentage of answers graded correctly.

## What you need before running it

1. **Python 3.10 or newer** installed on your computer.
2. The project files and its Python packages (`requirements.txt`).
3. The answer-sheet PDFs in `Dataset/Student_Pdf/`.
4. `Dataset/Question.txt` and
   `Dataset/Teacher_manual_marks_Anonymized.csv`.
5. A working Google Vision API key and active billing, as described above.

The transcription workbook
`Dataset/Students_1_to_50_Extracted_Answers.xlsx` is only needed to compare
results; it is not needed to run OCR. The project expects pseudonymous IDs such
as `Student_1`, not students’ names.

## Easy start on Windows

Open PowerShell in the project folder and run these setup commands:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

Enter your API key without displaying it in the terminal, then tell Python
where the project code is:

```powershell
$secureKey = Read-Host "Google Vision API key" -AsSecureString
$env:GOOGLE_API_KEY = [System.Net.NetworkCredential]::new("", $secureKey).Password
$env:PYTHONPATH = "src"
```

Process one answer sheet first:

```powershell
python -m assessment_ingestion --student-id Student_1
```

To process all mapped answer sheets:

```powershell
python -m assessment_ingestion --workers 4 --skip-existing
```

The all-student command can make many billable page requests. The program
prints progress and saves results under `data/processed/ocr/`. Keep the API key
private, and do not upload answer sheets unless you have permission to send
them to Google for processing.

### Optional: run automated checks

These checks do not call Google Vision and do not measure handwriting
recognition accuracy:

```powershell
python -m unittest discover -s tests -v
```

## Main parts of the program

<details>
<summary>Show what the code modules do</summary>

| Code file | In everyday language |
|---|---|
| `__main__.py` | Starts the program and handles the commands above. |
| `dataset.py` | Checks the question list and matches PDFs to anonymous student IDs. |
| `documents.py` | Opens PDFs and turns their pages into images. |
| `vision.py` | Sends page images to Google Vision and receives recognized text. |
| `preprocessing.py` | Tries optional image adjustments before OCR. |
| `profiling.py` | Notes page features such as orientation, blankness, and text amount. |
| `layout.py` | Uses word positions to put recognized words into reading order. |
| `segmentation.py` | Contains the earlier method for splitting text by question. |
| `generalized_segmentation.py` | Splits text into questions using configurable labels and evidence. |
| `mcq_layout.py` | Tries to read MCQ choices from their position on a page. |
| `classification.py` | Labels the kind of answer and flags uncertain cases. |
| `pipeline.py` | Connects reading, question matching, and answer creation. |
| `models.py` | Defines the shape of the saved page, word, and answer information. |
| `storage.py` | Saves OCR results. |
| `export.py` | Creates readable answer text and review reports. |
| `evaluation.py` | Calculates text, question-boundary, MCQ, and review measures. |
| `llm.py` | Connects to the optional Gemini service. |
| `llm_postprocessing.py` | Uses Gemini, when requested, to suggest which question text belongs to. |
| `errors.py` | Describes errors the program can report. |
| `__init__.py` | Identifies this folder as the Python package. |

The `scripts/` folder contains separate tools for comparing accuracy, running
OCR experiments, and preparing the optional results dashboard. The `frontend/`
folder contains the dashboard website files.

</details>

## Privacy and limitations

- Answer sheets may contain private student information. Get the required
  permission before sending scans to Google Vision.
- Keep API keys, student PDFs, generated OCR files, and student-specific
  reports private. Do not commit them to GitHub.
- OCR confidence is the service’s estimate about recognized words; it is not
  proof that an answer is correct.
- This project is a research prototype for organizing text. It is not an
  automatic grading system.

