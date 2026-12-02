from fastapi import APIRouter, HTTPException

from app.config import get_settings
from app.schemas import ArgumentExtractRequest, ArgumentExtractResponse
from app.services.arguments.extractor import ArgumentExtractor
from app.services.arguments.graph import build_argument_graph

router = APIRouter()
settings = get_settings()

_argument_extractor = None


def get_argument_extractor() -> ArgumentExtractor:
    global _argument_extractor
    if _argument_extractor is None:
        _argument_extractor = ArgumentExtractor(
            argument_model_path=settings.argument_model_path,
            stance_model_path=settings.stance_model_path,
            device_str=settings.inference_device,
        )
    return _argument_extractor


@router.post("/extract", response_model=ArgumentExtractResponse)
async def extract_arguments(request: ArgumentExtractRequest):
    if not request.text.strip():
        raise HTTPException(status_code=400, detail="Text cannot be empty.")

    if len(request.text) > settings.max_text_length:
        raise HTTPException(
            status_code=400,
            detail=f"Text exceeds maximum length of {settings.max_text_length} characters.",
        )

    try:
        extractor = get_argument_extractor()
    except FileNotFoundError as exc:
        raise HTTPException(
            status_code=503,
            detail=f"Claim and evidence extraction models are not available: {exc}",
        )

    result = extractor.extract(request.text)
    graph = build_argument_graph(result["components"], result["relations"])
    return ArgumentExtractResponse(**result, graph=graph)
