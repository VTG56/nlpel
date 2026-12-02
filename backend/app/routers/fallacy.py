from fastapi import APIRouter, HTTPException

from app.config import get_settings
from app.schemas import FallacyDetectRequest, FallacyDetectResponse
from app.services.fallacy.detector import FallacyDetector

router = APIRouter()
settings = get_settings()

_fallacy_detector = None


def get_fallacy_detector() -> FallacyDetector:
    global _fallacy_detector
    if _fallacy_detector is None:
        _fallacy_detector = FallacyDetector(model_dir=settings.fallacy_model_path)
    return _fallacy_detector


@router.post("/detect", response_model=FallacyDetectResponse)
async def detect_fallacies(request: FallacyDetectRequest):
    if not request.text.strip():
        raise HTTPException(status_code=400, detail="Text cannot be empty.")

    if len(request.text) > settings.max_text_length:
        raise HTTPException(
            status_code=400,
            detail=f"Text exceeds maximum length of {settings.max_text_length} characters.",
        )

    try:
        detector = get_fallacy_detector()
    except FileNotFoundError as exc:
        raise HTTPException(
            status_code=503,
            detail=f"Logical fallacy detection model is not available: {exc}",
        )

    result = detector.detect(request.text)
    return FallacyDetectResponse(**result)
