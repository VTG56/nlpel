from fastapi import APIRouter, HTTPException
from app.schemas import RewriteRequest, RewriteResponse
from app.config import get_settings
from app.services.rewriting.gemini import GeminiRewriteProvider

router = APIRouter()

@router.post("/rewrite", response_model=RewriteResponse)
async def rewrite_text(request: RewriteRequest):
    settings = get_settings()

    if not request.text.strip():
        raise HTTPException(status_code=400, detail="Text cannot be empty.")

    if not settings.gemini_api_key or settings.gemini_api_key == "your-gemini-api-key-here":
        raise HTTPException(
            status_code=503,
            detail="Rewriting service is not configured. Please set GEMINI_API_KEY in backend .env."
        )

    provider = GeminiRewriteProvider(settings.gemini_api_key)
    try:
        rewritten = await provider.rewrite(request.text, request.detections)
    except Exception as e:
        raise HTTPException(status_code=502, detail=f"Rewriting service error: {str(e)}")

    return RewriteResponse(
        original_text=request.text,
        rewritten_text=rewritten,
        provider=provider.provider_name
    )
