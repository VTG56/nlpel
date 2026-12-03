from pydantic import BaseModel, Field
from typing import Dict, Optional, List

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
    explanation_provider: Optional[str] = None

class AnalyzeRequest(BaseModel):
    text: str

class AnalyzeResponse(BaseModel):
    original_text: str
    detections: List[DetectedSpan]
    is_mock: bool
    model_version: str
    explanation_provider: Optional[str] = None

class RewriteRequest(BaseModel):
    text: str
    detections: List[DetectedSpan] = []

class RewriteResponse(BaseModel):
    original_text: str
    rewritten_text: str
    provider: str

class ErrorResponse(BaseModel):
    detail: str


class ArgumentComponent(BaseModel):
    id: str
    role: str
    text: str
    start: int
    end: int
    confidence: float = Field(ge=0.0, le=1.0)
    is_supported: Optional[bool] = None
    has_concrete_evidence: Optional[bool] = None
    evidence_note: Optional[str] = None


class ArgumentRelation(BaseModel):
    source_id: str
    target_id: str
    relation: str
    confidence: float = Field(ge=0.0, le=1.0)


class ArgumentExtractSummary(BaseModel):
    total_components: int
    main_claims: int
    claims: int
    evidence: int
    supporting_statements: int
    counterarguments: int
    unsupported_assertions: int


class ArgumentExtractRequest(BaseModel):
    text: str


class ArgumentGraphNode(BaseModel):
    id: str
    role: str
    text: str
    start: int
    end: int
    confidence: float = Field(ge=0.0, le=1.0)
    is_supported: Optional[bool] = None
    has_concrete_evidence: Optional[bool] = None
    evidence_note: Optional[str] = None
    in_degree: int = 0
    out_degree: int = 0


class ArgumentGraphEdge(BaseModel):
    id: str
    source: str
    target: str
    relation: str
    confidence: float = Field(ge=0.0, le=1.0)


class ArgumentGraph(BaseModel):
    nodes: List[ArgumentGraphNode] = []
    edges: List[ArgumentGraphEdge] = []


class ArgumentExtractResponse(BaseModel):
    original_text: str
    components: List[ArgumentComponent]
    relations: List[ArgumentRelation]
    summary: ArgumentExtractSummary
    graph: ArgumentGraph
    model_version: str
    disclaimer: str


class FallacyDetectRequest(BaseModel):
    text: str


class FallacyDetection(BaseModel):
    id: str
    text: str
    start: int
    end: int
    label: str
    confidence: float = Field(ge=0.0, le=1.0)
    abstained: bool
    granularity: str
    surrounding_context: Optional[str] = None
    explanation: str
    probabilities: Dict[str, float]


class FallacySummary(BaseModel):
    total_units: int
    ad_hominem: int
    false_dilemma: int
    straw_man: int
    uncertain: int
    no_fallacy: int


class FallacyDetectResponse(BaseModel):
    original_text: str
    detections: List[FallacyDetection]
    summary: FallacySummary
    model_version: str
    supported_labels: List[str]
    disclaimer: str


class HistorySaveRequest(BaseModel):
    title: Optional[str] = None
    original_text: str
    input_type: str = "pasted"
    filename: Optional[str] = None
    analysis: AnalyzeResponse
    neutral_rewrite: Optional[RewriteResponse] = None
    arguments: Optional[ArgumentExtractResponse] = None
    fallacies: Optional[FallacyDetectResponse] = None


class HistorySummaryItem(BaseModel):
    id: str
    title: str
    input_type: str
    filename: Optional[str] = None
    created_at: str
    model_version: str
    span_count: int
    has_rewrite: bool
    has_arguments: bool
    has_fallacies: bool
    preview_text: str


class HistoryListResponse(BaseModel):
    items: List[HistorySummaryItem]
    storage_mode: str


class HistoryRecordResponse(BaseModel):
    id: str
    title: str
    input_type: str
    filename: Optional[str] = None
    created_at: str
    original_text: str
    analysis: AnalyzeResponse
    neutral_rewrite: Optional[RewriteResponse] = None
    arguments: Optional[ArgumentExtractResponse] = None
    fallacies: Optional[FallacyDetectResponse] = None


class HistoryDeleteResponse(BaseModel):
    deleted: bool
    id: str
