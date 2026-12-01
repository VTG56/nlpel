export interface DetectedSpan {
  text: string;
  start: number;
  end: number;
  technique: string;
  detection_confidence: number;
  technique_confidence: number;
  explanation: string;
}

export interface AnalyzeResponse {
  original_text: string;
  detections: DetectedSpan[];
  is_mock: boolean;
  model_version: string;
}

export interface ExtractResponse {
  text: string;
  source: string;
  filename?: string;
  page_count?: number;
  char_count: number;
}

export interface RewriteResponse {
  original_text: string;
  rewritten_text: string;
  provider: string;
}

export type ArgumentRole =
  | "main_claim"
  | "claim"
  | "evidence"
  | "supporting_statement"
  | "counterargument"
  | "unsupported_assertion";

export interface ArgumentComponent {
  id: string;
  role: ArgumentRole;
  text: string;
  start: number;
  end: number;
  confidence: number;
  is_supported?: boolean | null;
  has_concrete_evidence?: boolean | null;
  evidence_note?: string | null;
}

export interface ArgumentRelation {
  source_id: string;
  target_id: string;
  relation: "supports" | "challenges" | "elaborates" | string;
  confidence: number;
}

export interface ArgumentExtractSummary {
  total_components: number;
  main_claims: number;
  claims: number;
  evidence: number;
  supporting_statements: number;
  counterarguments: number;
  unsupported_assertions: number;
}

export interface ArgumentExtractResponse {
  original_text: string;
  components: ArgumentComponent[];
  relations: ArgumentRelation[];
  summary: ArgumentExtractSummary;
  model_version: string;
  disclaimer: string;
}
