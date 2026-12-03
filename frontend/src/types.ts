export interface DetectedSpan {
  text: string;
  start: number;
  end: number;
  technique: string;
  detection_confidence: number;
  technique_confidence: number;
  explanation: string;
  explanation_provider?: string | null;
}

export interface AnalyzeResponse {
  original_text: string;
  detections: DetectedSpan[];
  is_mock: boolean;
  model_version: string;
  explanation_provider?: string | null;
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

export interface ArgumentGraphNode {
  id: string;
  role: ArgumentRole;
  text: string;
  start: number;
  end: number;
  confidence: number;
  is_supported?: boolean | null;
  has_concrete_evidence?: boolean | null;
  evidence_note?: string | null;
  in_degree: number;
  out_degree: number;
}

export interface ArgumentGraphEdge {
  id: string;
  source: string;
  target: string;
  relation: "supports" | "challenges" | "elaborates" | string;
  confidence: number;
}

export interface ArgumentGraph {
  nodes: ArgumentGraphNode[];
  edges: ArgumentGraphEdge[];
}

export interface ArgumentExtractResponse {
  original_text: string;
  components: ArgumentComponent[];
  relations: ArgumentRelation[];
  summary: ArgumentExtractSummary;
  graph: ArgumentGraph;
  model_version: string;
  disclaimer: string;
}

export type FallacyLabel =
  | "Ad Hominem"
  | "False Dilemma"
  | "Straw Man"
  | "Uncertain"
  | "No Fallacy";

export interface FallacyDetection {
  id: string;
  text: string;
  start: number;
  end: number;
  label: FallacyLabel | string;
  confidence: number;
  abstained: boolean;
  granularity: "sentence" | "argument" | string;
  surrounding_context?: string | null;
  explanation: string;
  probabilities: Record<string, number>;
}

export interface FallacySummary {
  total_units: number;
  ad_hominem: number;
  false_dilemma: number;
  straw_man: number;
  uncertain: number;
  no_fallacy: number;
}

export interface FallacyDetectResponse {
  original_text: string;
  detections: FallacyDetection[];
  summary: FallacySummary;
  model_version: string;
  supported_labels: string[];
  disclaimer: string;
}

export interface HistorySaveRequest {
  title?: string;
  original_text: string;
  input_type: "pasted" | "file";
  filename?: string | null;
  analysis: AnalyzeResponse;
  neutral_rewrite?: RewriteResponse | null;
  arguments?: ArgumentExtractResponse | null;
  fallacies?: FallacyDetectResponse | null;
}

export interface HistorySummaryItem {
  id: string;
  title: string;
  input_type: string;
  filename?: string | null;
  created_at: string;
  model_version: string;
  span_count: number;
  has_rewrite: boolean;
  has_arguments: boolean;
  has_fallacies: boolean;
  preview_text: string;
}

export interface HistoryListResponse {
  items: HistorySummaryItem[];
  storage_mode: string;
}

export interface HistoryRecordResponse {
  id: string;
  title: string;
  input_type: string;
  filename?: string | null;
  created_at: string;
  original_text: string;
  analysis: AnalyzeResponse;
  neutral_rewrite?: RewriteResponse | null;
  arguments?: ArgumentExtractResponse | null;
  fallacies?: FallacyDetectResponse | null;
}

export interface HistoryDeleteResponse {
  deleted: boolean;
  id: string;
}
