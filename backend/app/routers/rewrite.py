from fastapi import APIRouter, HTTPException

from app.schemas import RewriteRequest, RewriteResponse
from app.services.llm.fallback import LLMProvidersUnavailableError
from app.services.rewriting.gemini import GeminiRewriteProvider

router = APIRouter()


@router.post("/rewrite", response_model=RewriteResponse)
async def rewrite_text(request: RewriteRequest):
    if not request.text.strip():
        raise HTTPException(status_code=400, detail="Text cannot be empty.")

    provider = GeminiRewriteProvider()
    try:
        result = await provider.rewrite_with_metadata(request.text, request.detections)
    except LLMProvidersUnavailableError as exc:
        raise HTTPException(status_code=exc.status_code, detail=str(exc))
    except Exception as exc:
        raise HTTPException(
            status_code=502,
            detail=f"Neutral rewrite failed ({type(exc).__name__}). Please retry shortly.",
        )

    return RewriteResponse(
        original_text=request.text,
        rewritten_text=result.text,
        provider=result.display_label,
    )
