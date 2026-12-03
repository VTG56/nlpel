import React, { useEffect, useState } from "react";
import { AlertCircle, Check, Copy, Loader2, RefreshCw, Sparkles } from "lucide-react";
import { DetectedSpan, RewriteResponse } from "../types";
import { rewriteText } from "../services/api";

interface NeutralRewritePanelProps {
  originalText: string;
  detections: DetectedSpan[];
  initialRewrite?: RewriteResponse | null;
  onRewriteLoaded?: (rewrite: RewriteResponse) => void;
}

export const NeutralRewritePanel: React.FC<NeutralRewritePanelProps> = ({
  originalText,
  detections,
  initialRewrite = null,
  onRewriteLoaded,
}) => {
  const [rewrittenText, setRewrittenText] = useState<string | null>(
    initialRewrite?.rewritten_text ?? null
  );
  const [isLoading, setIsLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [copied, setCopied] = useState(false);
  const [provider, setProvider] = useState<string | null>(
    initialRewrite?.provider ?? null
  );

  useEffect(() => {
    setRewrittenText(initialRewrite?.rewritten_text ?? null);
    setProvider(initialRewrite?.provider ?? null);
    setError(null);
  }, [initialRewrite, originalText]);

  const handleGenerateRewrite = async () => {
    setIsLoading(true);
    setError(null);
    try {
      const res = await rewriteText(originalText, detections);
      setRewrittenText(res.rewritten_text);
      setProvider(res.provider);
      onRewriteLoaded?.(res);
    } catch (err: any) {
      setError(err.message || "Neutral rewrite is temporarily unavailable. Please retry.");
    } finally {
      setIsLoading(false);
    }
  };

  const handleCopy = () => {
    if (rewrittenText) {
      navigator.clipboard.writeText(rewrittenText);
      setCopied(true);
      setTimeout(() => setCopied(false), 2000);
    }
  };

  return (
    <div className="space-y-4">
      <div className="flex flex-wrap items-center justify-between gap-3 pb-3 border-b border-[#EAE5DC]">
        <div>
          <h3 className="text-sm font-semibold text-[#18181B]">
            Side-by-Side Neutral Rewrite
          </h3>
          <p className="text-xs text-[#57534E]">
            Replaces loaded framing while preserving factual claims, numbers, attribution, and uncertainty.
          </p>
        </div>

        <div className="flex items-center gap-2">
          {rewrittenText && (
            <>
              <button
                type="button"
                onClick={handleGenerateRewrite}
                disabled={isLoading}
                className="px-3 py-1.5 rounded-md border border-[#D6CFC2] bg-white hover:bg-[#FAF8F4] disabled:opacity-50 text-[#18181B] text-xs font-medium inline-flex items-center space-x-1.5 cursor-pointer"
              >
                <RefreshCw className={`w-3.5 h-3.5 ${isLoading ? "animate-spin" : ""}`} />
                <span>Regenerate</span>
              </button>
              <button
                type="button"
                onClick={handleCopy}
                className="px-3 py-1.5 rounded-md border border-[#D6CFC2] bg-white hover:bg-[#FAF8F4] text-[#18181B] text-xs font-medium inline-flex items-center space-x-1.5 cursor-pointer"
              >
                {copied ? (
                  <Check className="w-3.5 h-3.5 text-emerald-700" />
                ) : (
                  <Copy className="w-3.5 h-3.5" />
                )}
                <span>{copied ? "Copied" : "Copy Rewrite"}</span>
              </button>
            </>
          )}
        </div>
      </div>

      {error && (
        <div
          role="alert"
          className="p-3.5 rounded-md bg-amber-50 border border-amber-300 text-amber-950 text-xs flex items-start justify-between gap-3"
        >
          <div className="flex items-start space-x-2.5">
            <AlertCircle className="w-4 h-4 text-amber-700 flex-shrink-0 mt-0.5" />
            <div>
              <p className="font-semibold">Neutral Rewrite Unavailable</p>
              <p className="mt-0.5 text-amber-900">{error}</p>
            </div>
          </div>
          <button
            type="button"
            onClick={handleGenerateRewrite}
            disabled={isLoading}
            className="px-2.5 py-1 rounded border border-amber-400 bg-white hover:bg-amber-100 text-amber-950 text-xs font-medium flex-shrink-0 cursor-pointer"
          >
            Retry
          </button>
        </div>
      )}

      <div className="grid grid-cols-1 lg:grid-cols-2 gap-5">
        {/* Original Article Column */}
        <div className="p-5 rounded-md bg-white border border-[#E4DFD5]">
          <div className="flex items-center justify-between gap-2 pb-2.5 mb-3 border-b border-[#EAE5DC]">
            <span className="text-xs font-semibold uppercase tracking-wide text-[#57534E]">
              Original Text
            </span>
          </div>
          <div className="whitespace-pre-wrap font-serif text-[16px] leading-[1.8] text-[#18181B] max-h-[520px] overflow-y-auto">
            {originalText}
          </div>
        </div>

        {/* Neutral Rewrite Column */}
        <div className="p-5 rounded-md bg-[#FAF8F4] border border-[#D6CFC2]">
          <div className="flex items-center justify-between gap-2 pb-2.5 mb-3 border-b border-[#E4DFD5]">
            <span className="text-xs font-semibold uppercase tracking-wide text-[#57534E]">
              Neutral Rewrite
            </span>
            {rewrittenText && (
              <span
                className="text-[11px] font-mono px-2 py-0.5 rounded border border-[#D6CFC2] bg-white text-[#57534E]"
                data-testid="rewrite-provider-label"
              >
                {provider || "Saved record"}
              </span>
            )}
          </div>

          {rewrittenText ? (
            <div className="whitespace-pre-wrap font-serif text-[16px] leading-[1.8] text-[#18181B] max-h-[520px] overflow-y-auto">
              {rewrittenText}
            </div>
          ) : (
            <div className="py-12 px-4 text-center space-y-4">
              <div className="w-10 h-10 rounded-md bg-[#EEF3F8] border border-[#C8D5E3] flex items-center justify-center text-[#1E3A5F] mx-auto">
                <Sparkles className="w-5 h-5" />
              </div>
              <div className="space-y-1">
                <p className="text-sm font-medium text-[#18181B]">
                  Generate a neutral editorial rewrite
                </p>
                <p className="text-xs text-[#57534E] max-w-sm mx-auto">
                  Uses Gemini first and falls back to Groq if configured when Gemini is unavailable or rate-limited.
                </p>
              </div>
              <button
                type="button"
                onClick={handleGenerateRewrite}
                disabled={isLoading}
                className="px-5 py-2.5 rounded-md bg-[#1E3A5F] hover:bg-[#162C49] disabled:opacity-50 text-white text-xs font-medium inline-flex items-center space-x-2 cursor-pointer"
              >
                {isLoading ? (
                  <>
                    <Loader2 className="w-4 h-4 animate-spin" />
                    <span>Generating Neutral Rewrite...</span>
                  </>
                ) : (
                  <>
                    <Sparkles className="w-4 h-4" />
                    <span>Generate Neutral Rewrite</span>
                  </>
                )}
              </button>
            </div>
          )}
        </div>
      </div>
    </div>
  );
};
