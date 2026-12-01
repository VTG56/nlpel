# IMPLEMENTATION_STATUS.md — RhetoricLens MVP

## Project Overview
RhetoricLens is an NLP-powered propaganda and manipulation analysis application designed to make the persuasive structure of text visible, interpretable, and neutralizable.

---

## Completed Phases

### PHASE 0 — Project Foundation
- Initialized FastAPI backend and Vite + React + TypeScript frontend.
- Configured Tailwind CSS v4, CORS middleware, Pydantic settings (`.env.example`), and standard error handling.
- Created modular directory structure separating routers, schemas, services, and UI components.

### PHASE 1 — Text Input and Document Extraction
- Implemented robust document extraction service supporting:
  - Direct text paste (`POST /api/extract` with form data text)
  - PDF extraction using PyMuPDF (`fitz`)
  - Word document extraction using `python-docx`
  - Plain text reading with multi-encoding fallback (`utf-8`, `utf-8-sig`, `latin-1`, `cp1252`)
- Implemented text normalization and preprocessing while preserving character offsets.

### PHASE 2 — Propaganda Span Detection & Highlighting
- Implemented modular `DetectionProvider` base class and `MockDetectionProvider`.
- Mock provider uses advanced regex pattern matching to detect plausible propaganda techniques:
  - Loaded Language
  - Doubt / Skepticism
  - Exaggeration / Minimisation
  - Appeal to Fear
  - Appeal to Authority
  - Black-and-White Fallacy
- Returns exact start/end character offsets, confidence scores, technique categories, and grounded explanations.
- Frontend renders exact character highlights (`HighlightedText` component) with synchronized technique inspection cards (`DetectionPanel`).
- Clearly labels mock predictions as simulated demo data (`MockBadge`).

### PHASE 3 & 4 — Technique Classification & Neutral Rewriting
- Implemented `RewriteProvider` base class and `GeminiRewriteProvider` using Google Generative AI (`gemini-2.0-flash`).
- Rewriting instructions strictly enforce preservation of factual claims, names, dates, numbers, attribution, uncertainty, and author position while stripping unnecessarily inflammatory wording.
- Gracefully handles unconfigured API keys (returns 503 configuration notice without breaking the rest of the application).
- Created copy-to-clipboard functionality for the neutral rewrite.

### PHASE 5 — Claim and Evidence Extraction
- Downloaded and saved two Hugging Face datasets locally under `ml/datasets/`:
  - `ml/datasets/argument_mining/` (`giocantona/argument-mining-acc-windowfix-fulldoc`: 388 train / 48 validation / 50 test documents with BIO `CLAIM` & `PREMISE` spans)
  - `ml/datasets/perspectrum/` (`tasksource/perspectrum`: 2,939 train / 910 validation / 1,204 test claim-perspective pairs with `SUPPORT` / `UNDERMINE` labels)
- Trained two compact CPU-friendly ELECTRA-small models (`~51.5 MB` each):
  - **Model 3A (`ml/models/electra-argument-extractor/best`)**: BIO token classifier for claims & premises — held-out test `accuracy: 0.7146`, `macro_f1: 0.6271`, `weighted_f1: 0.7115` (`ml/evaluation/argument_extraction/test_results.json`).
  - **Model 3B (`ml/models/electra-stance-classifier/best`)**: Claim–evidence stance classifier (`SUPPORT` vs `UNDERMINE`) — held-out test `accuracy: 0.6678`, `macro_f1: 0.6641`, `weighted_f1: 0.6660` (`ml/evaluation/stance_classification/test_results.json`).
- Implemented `ArgumentExtractor` (`backend/app/services/arguments/extractor.py`) and `POST /api/arguments/extract` (`backend/app/routers/arguments.py`) to return `main_claim`, `claim`, `evidence`, `supporting_statement`, `counterargument`, and `unsupported_assertion` spans with exact character offsets, relationships (`supports`, `challenges`, `elaborates`), and evidence verification disclaimer.
- Added the **Claims & Evidence** tab (`frontend/src/components/ClaimEvidencePanel.tsx`) in `ResultsSection.tsx` with role filters, highlighted spans, and relation cards.

---

## API Endpoints (`/api`)

| Method | Endpoint | Description |
|---|---|---|
| `GET` | `/api/health` | Returns backend health status and version |
| `POST` | `/api/extract` | Accepts file (`.pdf`, `.docx`, `.txt`) or pasted text, extracts and normalizes text |
| `POST` | `/api/analyze` | Accepts text, runs detection provider, returns structured spans and confidence |
| `POST` | `/api/rewrite` | Accepts text and spans, returns neutral rewrite via Gemini LLM |
| `POST` | `/api/arguments/extract` | Extracts claims, evidence, counterarguments, unsupported assertions, and relations |

---

## Setup & Running Instructions

### Prerequisites
- Python 3.9+
- Node.js 18+

### 1. Backend Setup
```bash
cd backend
python -m venv venv
# On Windows:
venv\Scripts\activate
# On Linux/Mac:
# source venv/bin/activate

pip install -r requirements.txt

# Configure environment variables
cp .env.example .env
# (Optional) Add your GEMINI_API_KEY to .env for AI rewriting
```

### 2. Frontend Setup
```bash
cd frontend
npm install
```

### 3. Running the Application (Development)

**Terminal 1 — Backend:**
```bash
cd backend
# With virtual environment activated:
uvicorn app.main:app --reload --port 8000
```

**Terminal 2 — Frontend:**
```bash
cd frontend
npm run dev
```
Open `http://localhost:5173` in your browser.

---

## Environment Variables (`backend/.env`)
```env
GEMINI_API_KEY=your-gemini-api-key-here
MAX_FILE_SIZE_MB=10
MAX_TEXT_LENGTH=50000
CORS_ORIGINS=http://localhost:5173,http://localhost:3000
```

---

## Future ML Model Integration Guide (DeBERTa)
To replace the `MockDetectionProvider` with your fine-tuned DeBERTa token-classification model:
1. Implement a new class inheriting from `DetectionProvider` in `backend/app/services/detection/deberta.py`:
   ```python
   from .base import DetectionProvider
   from app.schemas import DetectedSpan

   class DebertaDetectionProvider(DetectionProvider):
       def __init__(self, model_path_or_checkpoint):
           # Load your fine-tuned PyTorch / Hugging Face model and tokenizer here
           ...

       @property
       def model_version(self) -> str:
           return "deberta-propaganda-v1.0"

       @property
       def is_mock(self) -> bool:
           return False

       def detect(self, text: str) -> list[DetectedSpan]:
           # Run token classification inference, map token labels to character offsets,
           # and return List[DetectedSpan]
           ...
   ```
2. Update `backend/app/routers/analyze.py` to instantiate `DebertaDetectionProvider` instead of `MockDetectionProvider`.
3. The frontend interface (`HighlightedText`, `DetectionPanel`, and API schemas) is already fully decoupled and will render real model predictions automatically without changes.
