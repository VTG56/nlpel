import re

def preprocess_text(text: str) -> str:
    """Clean and normalize extracted text while preserving structural paragraphs."""
    # Normalize line endings
    text = text.replace("\r\n", "\n").replace("\r", "\n")

    # Collapse multiple consecutive blank lines into paragraph breaks
    text = re.sub(r"\n{3,}", "\n\n", text)

    # Normalize horizontal whitespace within lines (preserve newlines)
    lines = text.split("\n")
    cleaned_lines = []
    for line in lines:
        normalized_line = re.sub(r"[^\S\n]+", " ", line).strip()
        cleaned_lines.append(normalized_line)

    text = "\n".join(cleaned_lines)
    return text.strip()
