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
