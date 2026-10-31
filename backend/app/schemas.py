from pydantic import BaseModel, Field
from typing import Optional, List

class HealthResponse(BaseModel):
    status: str
    version: str

class ExtractRequest(BaseModel):
    text: Optional[str] = None

class ExtractResponse(BaseModel):
    text: str
    source: str
    filename: Optional[str] = None
    page_count: Optional[int] = None
    char_count: int

class DetectedSpan(BaseModel):
    text: str
    start: int
    end: int
    technique: str
    detection_confidence: float = Field(ge=0.0, le=1.0)
    technique_confidence: float = Field(ge=0.0, le=1.0)
    explanation: str

class AnalyzeRequest(BaseModel):
    text: str

class AnalyzeResponse(BaseModel):
    original_text: str
    detections: List[DetectedSpan]
    is_mock: bool
    model_version: str

class RewriteRequest(BaseModel):
    text: str
    detections: List[DetectedSpan] = []

class RewriteResponse(BaseModel):
    original_text: str
    rewritten_text: str
    provider: str

class ErrorResponse(BaseModel):
    detail: str
