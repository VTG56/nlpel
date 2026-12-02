# RhetoricLens

**RhetoricLens** is an explainable NLP web application for inspecting how articles and arguments persuade. It combines fine-tuned DeBERTa propaganda models, ELECTRA claim/evidence/stance models, a NetworkX + React Flow argument graph, a logical fallacy classifier, optional Gemini neutral rewriting, and session-scoped Firestore analysis history.

---

## Implemented Features

- **Document & Text Input (`POST /api/extract`)**: Paste text directly or upload `.pdf`, `.docx`, or `.txt` files with character-offset-preserving normalization.
- **Propaganda Span & Technique Detection (`POST /api/analyze`)**: Fine-tuned DeBERTa token classifier for span detection paired with a 14-class DeBERTa technique classifier (`MockDetectionProvider` fallback if DeBERTa checkpoints are missing).
- **Span Explanations & Neutral Rewriting (`POST /api/rewrite`)**: Grounded explanations and neutral rewriting via Google Gemini (`gemini-3.6-flash` configured in backend), with deterministic fallback explanations when Gemini is unconfigured or unavailable.
- **Claims, Evidence & Stance Extraction (`POST /api/arguments/extract`)**: Fine-tuned ELECTRA models extract `main_claim`, `claim`, `evidence`, `supporting_statement`, `counterargument`, and `unsupported_assertion` spans with directed `supports`, `challenges`, and `elaborates` relations.
- **Interactive Full-Screen Argument Graph**: NetworkX `DiGraph` returned with `POST /api/arguments/extract` (`graph`) and rendered in React Flow inside **Claims & Evidence** with a top-down branch layout, role-distinct nodes, labeled arrows, focus dimming, pan/zoom, **Main Claim**, **Fit View**, and **Full Screen** (`Escape` sync).
- **Logical Fallacy Detection (`POST /api/fallacies/detect`)**: Independent of Gemini and propaganda labels; evaluates sentence/argument units for **Ad Hominem**, **False Dilemma**, **Straw Man**, and **No Fallacy**, abstaining as **Uncertain** when below confidence/margin thresholds.
- **Saved Analysis History (`GET/POST /api/history`, `GET/DELETE /api/history/{id}`)**: Explicit **Save Analysis**, **History**, **Reopen** (restores saved outputs without re-running models or Gemini), and **Delete** backed by FastAPI + Firestore with HMAC-signed `HttpOnly` session cookies (`rhetoriclens_session`). Uploaded file bytes are never stored in Firestore.
- **Future Work — Phase 8 (Cross-Tab Audio Capture & Transcription)**: Intentionally skipped in this release.

---

## Prerequisites (Windows)

- **Python** `3.11+`
- **Node.js** `18+` (includes `npm` and `npx`)
- **Java (JRE/JDK 11+)** on `PATH` (required to run the local Firebase Firestore Emulator; verify with `java -version`)
- **Git**

---

## Fresh Clone Setup on Windows (PowerShell)

Run all commands below from the **repository root** (`nlpel/`).

### 1. Place or Generate Model Checkpoints

| Checkpoint Directory | Role | How Teammates Obtain / Generate It |
|---|---|---|
| `ml/models/deberta-propaganda-final/best` | Binary propaganda span detector (DeBERTa-v3-base) | Extract `models_share.zip` (shared out-of-band, not in Git) into `ml/models/`, or train via `python ml/training/train_final.py` using `ml/processed/final/`. |
| `ml/models/deberta-technique-balanced/best` | 14-class SemEval propaganda technique classifier | Extract `models_share.zip` into `ml/models/`, or train via `python ml/training/train_technique_balanced.py` using `ml/processed/techniques_final/`. |
| `ml/models/electra-argument-extractor/best` | Claim & premise BIO extractor (ELECTRA-small) | Extract `models_phase5_share.zip` (shared out-of-band, not in Git) into `ml/models/`, or run `python ml/training/prepare_argument_datasets.py` then `python ml/training/train_argument_extractor.py`. |
| `ml/models/electra-stance-classifier/best` | Claim–evidence `SUPPORT`/`UNDERMINE` classifier (ELECTRA-small) | Extract `models_phase5_share.zip` into `ml/models/`, or run `python ml/training/prepare_argument_datasets.py` then `python ml/training/train_stance_classifier.py`. |
| `ml/models/tfidf-fallacy-classifier/best` | Logical fallacy classifier (`Ad Hominem`, `False Dilemma`, `Straw Man`, `No Fallacy`) | Generate locally in seconds from official LOGIC + CoCoLoFa splits: `.\backend\venv\Scripts\python.exe ml\training\prepare_fallacy_datasets.py` followed by `.\backend\venv\Scripts\python.exe ml\training\train_fallacy_classifier.py`. |

*(If `deberta-*` checkpoints are omitted, `/api/analyze` falls back to `MockDetectionProvider`; `/api/arguments/extract` and `/api/fallacies/detect` require their respective checkpoints and return `503` if missing.)*

### 2. Install Backend & Frontend Dependencies

```powershell
# Backend virtual environment & dependencies
cd backend
python -m venv venv
.\venv\Scripts\python.exe -m pip install -r requirements.txt
# Optional: install test runner dependencies (pytest + httpx)
.\venv\Scripts\python.exe -m pip install -r requirements-dev.txt
Copy-Item .env.example .env
cd ..

# Frontend dependencies
cd frontend
npm install
cd ..
```

---

## Running Locally (3 Separate PowerShell Terminals)

Start services in this order so the backend connects to the Firestore emulator before serving history requests:

### Terminal 1 — Firestore Emulator (port `8085`)
Verify `java -version` succeeds first, then run from the repo root:
```powershell
npx --yes firebase-tools emulators:start --only firestore --project rhetoriclens-local
```
- Emulator endpoint: `127.0.0.1:8085` (configured in [firebase.json](firebase.json) with client-deny rules in [firestore.rules](firestore.rules)).
- **Retaining emulator data across restarts**: `firebase-tools` (`15.37.0`) documents `--import` and `--export-on-exit` flags via `emulators:start --help`:
  ```powershell
  npx --yes firebase-tools emulators:start --only firestore --project rhetoriclens-local --import=./emulator-data --export-on-exit
  ```
  *(Note: flag availability is confirmed from CLI `--help`; an actual stop/restart data-retention cycle was not executed in this checkout.)*

### Terminal 2 — FastAPI Backend (port `8000`)
From the repo root:
```powershell
cd backend
.\venv\Scripts\uvicorn.exe app.main:app --port 8000
```
- Health check URL: `http://127.0.0.1:8000/api/health` (expected: `{"status":"healthy","version":"0.1.0"}`)
- Interactive API docs: `http://127.0.0.1:8000/docs`

### Terminal 3 — Vite Frontend (port `5173`)
From the repo root:
```powershell
cd frontend
npm run dev
```
- Frontend URL: `http://localhost:5173/`

---

## Environment Variables (`backend/.env`)

Copy [backend/.env.example](backend/.env.example) to `backend/.env`. Never commit real `.env` files, `backend/.session_secret`, Firebase service-account JSONs, or `emulator-data/` exports (all excluded in [.gitignore](.gitignore)).

| Variable | Required? | Default / Placeholder | Purpose |
|---|---|---|---|
| `GEMINI_API_KEY` | Optional | `your-gemini-api-key-here` | Enables `/api/rewrite` and LLM span explanations. |
| `MAX_FILE_SIZE_MB` | Optional | `10` | Upload size limit for `/api/extract`. |
| `MAX_TEXT_LENGTH` | Optional | `50000` | Maximum input character count. |
| `CORS_ORIGINS` | Required for UI | `http://localhost:5173,http://localhost:3000` | Allowed frontend origins (with `allow_credentials=True` for session cookies). |
| `DETECTION_MODEL_PATH` | Optional | `../ml/models/deberta-propaganda-final/best` | Path to binary propaganda DeBERTa checkpoint. |
| `TECHNIQUE_MODEL_PATH` | Optional | `../ml/models/deberta-technique-balanced/best` | Path to 14-class technique DeBERTa checkpoint. |
| `TECHNIQUE_LABEL_MAP_PATH` | Optional | `../ml/processed/techniques_final/label_map.json` | Technique ID-to-label map. |
| `ARGUMENT_MODEL_PATH` | Optional | `../ml/models/electra-argument-extractor/best` | Path to ELECTRA argument extractor checkpoint. |
| `STANCE_MODEL_PATH` | Optional | `../ml/models/electra-stance-classifier/best` | Path to ELECTRA stance classifier checkpoint. |
| `FALLACY_MODEL_PATH` | Optional | `../ml/models/tfidf-fallacy-classifier/best` | Path to TF-IDF logical fallacy model directory. |
| `INFERENCE_DEVICE` | Optional | `cpu` | `cpu` or `cuda`. |
| `DETECTION_THRESHOLD` | Optional | `0.40` | Token probability threshold for DeBERTa span extraction. |
| `FIREBASE_PROJECT_ID` | For History | `rhetoriclens-local` | Firestore project ID. |
| `FIREBASE_CREDENTIALS_PATH` | Cloud only | *(empty)* | Path to backend-only service-account JSON for live Firebase. Keep empty when using the emulator. |
| `FIRESTORE_EMULATOR_HOST` | Emulator only | `127.0.0.1:8085` | Connects backend to the local Firestore emulator when `FIREBASE_CREDENTIALS_PATH` is empty. |
| `FIRESTORE_COLLECTION` | Optional | `analyses` | Firestore collection name. |
| `SESSION_SECRET` | Optional | *(empty)* | HMAC signing secret for `HttpOnly` session cookies. If left empty, FastAPI generates and stores one in gitignored `backend/.session_secret`. |

### Behavior Without Gemini, Quota Exhaustion, or Firestore
- **No `GEMINI_API_KEY` or quota exhausted**: `/api/analyze` automatically uses deterministic fallback explanations, `/api/rewrite` returns HTTP `503` (unconfigured) or `502` (API/quota error), and document extraction, DeBERTa detection, ELECTRA claims & argument graph, logical fallacy detection, and history all continue working normally.
- **Firestore unavailable**: `/api/history*` endpoints return HTTP `503`, and the React UI shows a non-blocking **Analysis History Unavailable** notice while leaving all analysis tabs usable.
- **History environment note**: Analysis history has been **verified on the local Firestore emulator (`127.0.0.1:8085`)** only. Live cloud Firebase deployment has **not** been tested/verified in this repository.

---

## Demo Walkthrough

1. Open `http://localhost:5173/` and verify **Backend Connected** appears in the header.
2. Paste an article (or upload a `.pdf`, `.docx`, or `.txt` file) and click **Analyze**.
3. Inspect **Highlighted Text** (DeBERTa spans and technique cards on the right).
4. Open **Claims & Evidence** to explore the interactive **Argument Graph** (use **Main Claim**, **Fit View**, **Full Screen**, and click any node to highlight its branch and inspect its exact source wording).
5. Open **Logical Fallacies** to review sentence/argument predictions (`Ad Hominem`, `False Dilemma`, `Straw Man`, `Uncertain`, `No Fallacy`) with surrounding context.
6. Optionally open **Neutral Rewrite** to generate a Gemini rewrite (requires a valid `GEMINI_API_KEY` with available quota).
7. Click **Save Analysis** in the results header to persist the current snapshot to your session history, return to the home view (or click **History** in the header), refresh the page, and test **Reopen** and **Delete**.

---

## Tracked Evaluation Reports

- **Propaganda Span Detection (DeBERTa)**: [ml/evaluation/final_test/test_results.json](ml/evaluation/final_test/test_results.json) (`56` test articles, threshold `0.40`: character-level P `0.3636`, R `0.6753`, F1 `0.4727`)
- **Propaganda Technique Classification (DeBERTa)**: [ml/evaluation/technique_test/technique_test_report.txt](ml/evaluation/technique_test/technique_test_report.txt) & [ml/evaluation/technique_test/technique_test_results.json](ml/evaluation/technique_test/technique_test_results.json) (`858` spans, 14 classes: accuracy `0.46`, macro F1 `0.34`, weighted F1 `0.48`)
- **Claim & Premise Extraction (ELECTRA)**: [ml/evaluation/argument_extraction/test_report.txt](ml/evaluation/argument_extraction/test_report.txt) & [ml/evaluation/argument_extraction/test_results.json](ml/evaluation/argument_extraction/test_results.json) (`58,743` BIO tokens: accuracy `0.7146`, macro F1 `0.6271`, weighted F1 `0.7115`)
- **Claim–Evidence Stance (ELECTRA)**: [ml/evaluation/stance_classification/test_report.txt](ml/evaluation/stance_classification/test_report.txt) & [ml/evaluation/stance_classification/test_results.json](ml/evaluation/stance_classification/test_results.json) (`1,204` pairs: accuracy `0.6678`, macro F1 `0.6641`, weighted F1 `0.6660`)
- **Logical Fallacy Detection (TF-IDF + LogisticRegression)**: [ml/evaluation/fallacy_detection/test_results.json](ml/evaluation/fallacy_detection/test_results.json) (`467` LOGIC + CoCoLoFa test items: accuracy `0.8972`, macro F1 `0.7798`; with abstention on `410` answered items: accuracy `0.9488`, macro F1 `0.8756`)

---

## Testing Commands

```powershell
# Backend test suite (requires Firestore emulator running at 127.0.0.1:8085 for test_history.py)
cd backend
.\venv\Scripts\pytest.exe -v
cd ..

# Frontend TypeScript check + production build
cd frontend
npm run build
cd ..
```

### Verified vs. Pending Checks

- **Verified via HTTP/API & CLI**:
  - `GET /api/health`, `POST /api/analyze` (real DeBERTa), `POST /api/arguments/extract` (real ELECTRA + NetworkX `graph`), `POST /api/fallacies/detect` (TF-IDF baseline), and `GET/POST/DELETE /api/history*` against the local Firestore emulator (`127.0.0.1:8085`), including two-session isolation (`403 Forbidden`) and `503` fallback when Firestore is unreachable.
  - `npm run build` (`tsc && vite build`).
- **Pending / Unverified**:
  - Interactive Chrome/Edge UI walkthrough (browser automation was unavailable without Chrome remote debugging `DevToolsActivePort`).
  - Reopening a saved analysis that includes a completed Gemini `neutral_rewrite` (Gemini rewrite returned `502` during the live history test).
  - Live cloud Firebase deployment (`FIREBASE_CREDENTIALS_PATH`).
  - Emulator `--import` / `--export-on-exit` restart retention cycle (flags confirmed via `--help`, not runtime-tested).
