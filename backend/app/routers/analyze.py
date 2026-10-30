from fastapi import APIRouter, HTTPException
from app.schemas import AnalyzeRequest, AnalyzeResponse
from app.config import get_settings
from app.services.detection.mock import MockDetectionProvider

router = APIRouter()
settings = get_settings()

@router.post("/analyze", response_model=AnalyzeResponse)
async def analyze_text(request: AnalyzeRequest):
    if not request.text.strip():
        raise HTTPException(status_code=400, detail="Text cannot be empty.")

    if len(request.text) > settings.max_text_length:
        raise HTTPException(
            status_code=400,
            detail=f"Text exceeds maximum length of {settings.max_text_length} characters."
        )

    provider = MockDetectionProvider()
    detections = provider.detect(request.text)

    return AnalyzeResponse(
        original_text=request.text,
        detections=detections,
        is_mock=provider.is_mock,
        model_version=provider.model_version
    )
