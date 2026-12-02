import React, { useEffect, useState } from 'react';
import { Copy, Check, Sparkles, Loader2, Lock } from 'lucide-react';
import { DetectedSpan, RewriteResponse } from "../types";
import { rewriteText } from '../services/api';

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
  const [provider, setProvider] = useState<string | null>(initialRewrite?.provider ?? null);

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
      setError(err.message || "Failed to generate neutral rewrite.");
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
      <div className="flex items-center justify-between">
        <div>
          <h3 className="text-sm font-semibold text-white">Neutral Rewritten Version</h3>
          <p className="text-xs text-slate-400">
            Removes loaded or manipulative wording while preserving core factual claims and attribution.
          </p>
        </div>

        {rewrittenText && (
          <button
            onClick={handleCopy}
            className="px-3 py-1.5 rounded-lg bg-slate-800 hover:bg-slate-700 text-slate-200 text-xs font-medium flex items-center space-x-1.5 transition-colors border border-slate-700"
          >
            {copied ? <Check className="w-3.5 h-3.5 text-emerald-400" /> : <Copy className="w-3.5 h-3.5" />}
            <span>{copied ? 'Copied!' : 'Copy Rewrite'}</span>
          </button>
        )}
      </div>

      {error && (
        <div className="p-4 rounded-xl bg-amber-500/10 border border-amber-500/30 text-amber-300 text-xs flex items-start space-x-3">
          <Lock className="w-4 h-4 text-amber-400 flex-shrink-0 mt-0.5" />
          <div>
            <p className="font-semibold mb-1">Rewriting Service Unavailable</p>
            <p>{error}</p>
          </div>
        </div>
      )}

      {rewrittenText ? (
        <div className="p-4 rounded-xl bg-slate-950 border border-slate-800 text-sm leading-relaxed text-slate-200 relative">
          <div className="absolute top-3 right-3 text-[10px] px-2 py-0.5 rounded bg-indigo-500/10 text-indigo-400 border border-indigo-500/20 font-mono">
            Provider: {provider}
          </div>
          <p className="whitespace-pre-wrap pt-4 sm:pt-0">{rewrittenText}</p>
        </div>
      ) : (
        <div className="p-8 rounded-xl bg-slate-950/60 border border-slate-800 text-center space-y-4">
          <div className="w-12 h-12 rounded-xl bg-indigo-600/20 border border-indigo-500/30 flex items-center justify-center text-indigo-400 mx-auto">
            <Sparkles className="w-6 h-6" />
          </div>
          <div>
            <p className="text-sm font-medium text-slate-200">Generate a balanced, objective rewrite</p>
            <p className="text-xs text-slate-500 mt-1 max-w-md mx-auto">
              Uses Gemini LLM to transform emotive or manipulative rhetoric into professional journalistic reporting. Requires backend GEMINI_API_KEY.
            </p>
          </div>
          <button
            onClick={handleGenerateRewrite}
            disabled={isLoading}
            className="px-5 py-2.5 rounded-xl bg-indigo-600 hover:bg-indigo-500 disabled:opacity-50 text-white text-xs font-medium inline-flex items-center space-x-2 transition-all shadow-lg shadow-indigo-600/20"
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
  );
};
