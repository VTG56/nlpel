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

---

## Replacing the Mock Detection Provider with your Fine-Tuned DeBERTa Model

1. Create `backend/app/services/detection/deberta.py`.
2. Inherit from `DetectionProvider` (located in `backend/app/services/detection/base.py`).
3. Implement `detect(self, text: str) -> list[DetectedSpan]` to run your DeBERTa model inference, returning exact character start/end offsets, technique labels, confidence scores, and explanations.
4. Set `is_mock = False` and update `model_version`.
5. Update `backend/app/routers/analyze.py` to instantiate your `DebertaDetectionProvider` instead of `MockDetectionProvider`.
