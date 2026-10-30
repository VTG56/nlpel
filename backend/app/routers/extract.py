from fastapi import APIRouter, UploadFile, File, Form, HTTPException
from typing import Optional

from app.schemas import ExtractResponse
from app.config import get_settings
from app.services.extraction import extract_from_pdf, extract_from_docx, extract_from_txt
from app.services.preprocessing import preprocess_text

router = APIRouter()
settings = get_settings()

@router.post("/extract", response_model=ExtractResponse)
async def extract_document(
    file: Optional[UploadFile] = File(None),
    text: Optional[str] = Form(None)
):
    extracted_text = ""
    source = "paste"
    filename = None
    page_count = None

    if file is not None:
        filename = file.filename or "uploaded_file"
        contents = await file.read()

        # Validate size
        max_bytes = settings.max_file_size_mb * 1024 * 1024
        if len(contents) > max_bytes:
            raise HTTPException(
                status_code=400,
                detail=f"File exceeds maximum allowed size of {settings.max_file_size_mb}MB"
            )

        ext = filename.lower().split(".")[-1]
        try:
            if ext == "pdf":
                extracted_text, page_count = extract_from_pdf(contents)
                source = "pdf"
            elif ext == "docx":
                extracted_text = extract_from_docx(contents)
                source = "docx"
            elif ext == "txt":
                extracted_text = extract_from_txt(contents)
                source = "txt"
            else:
                raise HTTPException(
                    status_code=400,
                    detail=f"Unsupported file format: .{ext}. Supported formats: .pdf, .docx, .txt"
                )
        except ValueError as ve:
            raise HTTPException(status_code=400, detail=str(ve))
        except Exception as e:
            raise HTTPException(status_code=500, detail=f"Extraction failed: {str(e)}")

    elif text is not None:
        extracted_text = text
        source = "paste"
    else:
        raise HTTPException(status_code=400, detail="Either 'file' or 'text' must be provided.")

    cleaned_text = preprocess_text(extracted_text)

    if len(cleaned_text) > settings.max_text_length:
        raise HTTPException(
            status_code=400,
            detail=f"Extracted text exceeds maximum length of {settings.max_text_length} characters."
        )

    if not cleaned_text:
        raise HTTPException(status_code=400, detail="Extracted text is empty.")

    return ExtractResponse(
        text=cleaned_text,
        source=source,
        filename=filename,
        page_count=page_count,
        char_count=len(cleaned_text)
    )
