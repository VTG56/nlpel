import io
from docx import Document

try:
    import fitz  # PyMuPDF
except ImportError:
    fitz = None

def extract_from_pdf(content: bytes) -> tuple[str, int]:
    """Extract text and page count from PDF bytes using PyMuPDF."""
    if fitz is None:
        raise ValueError("PyMuPDF is not installed on the backend.")

    doc = fitz.open(stream=content, filetype="pdf")
    page_count = len(doc)
    pages = []

    for page in doc:
        page_text = page.get_text()
        if page_text.strip():
            pages.append(page_text)

    doc.close()

    if not pages:
        raise ValueError(
            "No extractable text found in this PDF. "
            "It appears to be scanned or image-based. "
            "OCR is not supported in this initial release."
        )

    text = "\n\n".join(pages)
    return text, page_count

def extract_from_docx(content: bytes) -> str:
    """Extract text from DOCX bytes using python-docx."""
    doc = Document(io.BytesIO(content))
    paragraphs = [p.text for p in doc.paragraphs if p.text.strip()]
    if not paragraphs:
        raise ValueError("No text content found in this Word document.")
    return "\n\n".join(paragraphs)

def extract_from_txt(content: bytes) -> str:
    """Extract text from TXT bytes with fallback encodings."""
    for enc in ["utf-8", "utf-8-sig", "latin-1", "cp1252"]:
        try:
            return content.decode(enc)
        except (UnicodeDecodeError, ValueError):
            continue
    raise ValueError("Unable to decode text file. Unsupported encoding.")
