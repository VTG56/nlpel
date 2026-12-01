# RhetoricLens

**RhetoricLens** is an NLP-powered propaganda and manipulation analysis application that reveals where persuasive techniques occur, how arguments are constructed, and how content can be rewritten more neutrally.

---

## Architecture

- **Backend**: Python + FastAPI + PyMuPDF (`backend/`)
- **Frontend**: Vite + React + TypeScript + Tailwind CSS (`frontend/`)
- **Detection**: Modular provider interface supporting `MockDetectionProvider` (extensible for future fine-tuned DeBERTa model)
- **Rewriting**: Configurable LLM integration via Google Gemini API

---

## Setup Instructions

### 1. Backend Setup

```bash
cd backend
python -m venv venv
# On Windows:
venv\Scripts\activate
# On Linux/macOS:
# source venv/bin/activate

pip install -r requirements.txt
cp .env.example .env
# (Optional) Add your Gemini API key to .env for neutral rewriting
```

To run the backend server:
```bash
uvicorn app.main:app --reload --port 8000
```
Backend API docs available at: http://localhost:8000/docs

### 2. Frontend Setup

```bash
cd frontend
npm install
npm run dev
```
Frontend available at: http://localhost:5173

---

## Environment Variables

Create a `backend/.env` file based on `backend/.env.example`:

```env
GEMINI_API_KEY=your-gemini-api-key-here
MAX_FILE_SIZE_MB=10
MAX_TEXT_LENGTH=50000
CORS_ORIGINS=http://localhost:5173,http://localhost:3000
```

---

## API Endpoints

- `GET /api/health` — Check backend health status
- `POST /api/extract` — Extract text from uploaded document (`.pdf`, `.docx`, `.txt`) or pasted text
- `POST /api/analyze` — Analyze text for manipulative rhetoric spans and techniques
- `POST /api/rewrite` — Generate a neutral rewrite preserving factual claims and attribution
- `POST /api/arguments/extract` — Extract claims, supporting evidence, counterarguments, unsupported assertions, and argument relations

---

## Replacing the Mock Detection Provider with your Fine-Tuned DeBERTa Model

1. Create `backend/app/services/detection/deberta.py`.
2. Inherit from `DetectionProvider` (located in `backend/app/services/detection/base.py`).
3. Implement `detect(self, text: str) -> list[DetectedSpan]` to run your DeBERTa model inference, returning exact character start/end offsets, technique labels, confidence scores, and explanations.
4. Set `is_mock = False` and update `model_version`.
5. Update `backend/app/routers/analyze.py` to instantiate your `DebertaDetectionProvider` instead of `MockDetectionProvider`.

---

## Datasets & Phase 5 Models Setup (Teammate Guide)

- **Phases 2–3 (Propaganda Span & Technique Detection)**:
  - **Dataset**: SemEval-2020 Task 11 (`ml/datasets/semeval2020/`, extracted from `datasets.zip`)
  - **Models**: `deberta-propaganda-final/best` and `deberta-technique-balanced/best` (`ml/models/`, extracted from `models_share.zip`)
- **Phase 5 (Claim & Evidence Extraction)**:
  - **Dataset 1 (Claim & Premise Span Extraction)**: [`giocantona/argument-mining-acc-windowfix-fulldoc`](https://huggingface.co/datasets/giocantona/argument-mining-acc-windowfix-fulldoc) (388 train / 48 validation / 50 test documents with `O`, `B/I-PREMISE`, `B/I-CLAIM` BIO tags; ~1.5 MB)
  - **Dataset 2 (Support vs. Counterargument Stance)**: [`tasksource/perspectrum`](https://huggingface.co/datasets/tasksource/perspectrum) (2,939 train / 910 validation / 1,204 test claim–perspective pairs with `SUPPORT` / `UNDERMINE` labels)
  - Download both Phase 5 datasets locally:
    ```bash
    pip install datasets
    python ml/training/prepare_argument_datasets.py
    ```
  - Train / evaluate the two compact `~51.5 MB` ELECTRA-small models (or copy `ml/models/electra-argument-extractor/best` and `ml/models/electra-stance-classifier/best` from a teammate):
    ```bash
    python ml/training/train_argument_extractor.py
    python ml/training/train_stance_classifier.py
    ```
