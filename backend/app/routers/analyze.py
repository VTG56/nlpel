from fastapi import APIRouter, HTTPException
from app.schemas import AnalyzeRequest, AnalyzeResponse
from app.config import get_settings
from app.services.detection.deberta import DebertaDetectionProvider
from app.services.detection.mock import MockDetectionProvider

router = APIRouter()
settings = get_settings()

# Initialize detection provider singleton on startup / first import
_detector = None

def get_detector():
    global _detector
    if _detector is None:
        try:
            _detector = DebertaDetectionProvider(
                detection_model_path=settings.detection_model_path,
                technique_model_path=settings.technique_model_path,
                technique_label_map_path=settings.technique_label_map_path,
                device_str=settings.inference_device,
                threshold=settings.detection_threshold
            )
        except Exception as e:
            print(f"WARNING: Failed to load real DeBERTa models ({e}). Falling back to MockDetectionProvider.")
            _detector = MockDetectionProvider()
    return _detector

@router.post("/analyze", response_model=AnalyzeResponse)
async def analyze_text(request: AnalyzeRequest):
    if not request.text.strip():
        raise HTTPException(status_code=400, detail="Text cannot be empty.")

    if len(request.text) > settings.max_text_length:
        raise HTTPException(
            status_code=400,
            detail=f"Text exceeds maximum length of {settings.max_text_length} characters."
        )

    provider = get_detector()
    detections = provider.detect(request.text)
    providers = [d.explanation_provider for d in detections if d.explanation_provider]
    primary_expl_provider = next(
        (p for p in providers if p != "Local fallback"),
        providers[0] if providers else None,
    )

    return AnalyzeResponse(
        original_text=request.text,
        detections=detections,
        is_mock=provider.is_mock,
        model_version=provider.model_version,
        explanation_provider=primary_expl_provider,
    )
