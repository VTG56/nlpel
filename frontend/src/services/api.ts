const API_BASE = "http://localhost:8000/api";

import {
  ExtractResponse,
  AnalyzeResponse,
  RewriteResponse,
  DetectedSpan,
  ArgumentExtractResponse,
} from "../types";

export async function checkHealth(): Promise<{ status: string; version: string }> {
  const res = await fetch(`${API_BASE}/health`);
  if (!res.ok) throw new Error("Health check failed");
  return res.json();
}

export async function extractDocument(file?: File, text?: string): Promise<ExtractResponse> {
  const formData = new FormData();
  if (file) {
    formData.append("file", file);
  }
  if (text) {
    formData.append("text", text);
  }

  const res = await fetch(`${API_BASE}/extract`, {
    method: "POST",
    body: formData,
  });

  if (!res.ok) {
    const err = await res.json().catch(() => ({ detail: "Extraction failed" }));
    throw new Error(err.detail || "Extraction failed");
  }

  return res.json();
}

export async function analyzeText(text: string): Promise<AnalyzeResponse> {
  const res = await fetch(`${API_BASE}/analyze`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ text }),
  });

  if (!res.ok) {
    const err = await res.json().catch(() => ({ detail: "Analysis failed" }));
    throw new Error(err.detail || "Analysis failed");
  }

  return res.json();
}

export async function rewriteText(text: string, detections: DetectedSpan[]): Promise<RewriteResponse> {
  const res = await fetch(`${API_BASE}/rewrite`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ text, detections }),
  });

  if (!res.ok) {
    const err = await res.json().catch(() => ({ detail: "Rewriting failed" }));
    throw new Error(err.detail || "Rewriting failed");
  }

  return res.json();
}

export async function extractArguments(text: string): Promise<ArgumentExtractResponse> {
  const res = await fetch(`${API_BASE}/arguments/extract`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ text }),
  });

  if (!res.ok) {
    const err = await res.json().catch(() => ({ detail: "Claim & evidence extraction failed" }));
    throw new Error(err.detail || "Claim & evidence extraction failed");
  }

  return res.json();
}
