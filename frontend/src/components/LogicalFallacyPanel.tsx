import React, { useEffect, useState } from "react";
import {
  CheckCircle2,
  HelpCircle,
  Info,
  Loader2,
  RefreshCw,
  Scale,
  ShieldAlert,
} from "lucide-react";
import { detectFallacies } from "../services/api";
import { FallacyDetection, FallacyDetectResponse } from "../types";

interface LogicalFallacyPanelProps {
  originalText: string;
  initialData?: FallacyDetectResponse | null;
  onDataLoaded?: (data: FallacyDetectResponse) => void;
}

const FALLACY_STYLES: Record<
  string,
  {
    label: string;
    badge: string;
    highlight: string;
    dot: string;
  }
> = {
  "Ad Hominem": {
    label: "Ad Hominem",
    badge: "bg-rose-500/15 text-rose-300 border-rose-500/30",
    highlight: "bg-rose-500/25 border-b-2 border-rose-400 text-rose-100",
    dot: "bg-rose-400",
  },
  "False Dilemma": {
    label: "False Dilemma",
    badge: "bg-amber-500/15 text-amber-300 border-amber-500/30",
    highlight: "bg-amber-500/25 border-b-2 border-amber-400 text-amber-100",
    dot: "bg-amber-400",
  },
  "Straw Man": {
    label: "Straw Man",
    badge: "bg-violet-500/15 text-violet-300 border-violet-500/30",
    highlight: "bg-violet-500/25 border-b-2 border-violet-400 text-violet-100",
    dot: "bg-violet-400",
  },
  Uncertain: {
    label: "Uncertain",
    badge: "bg-slate-600/25 text-slate-300 border-slate-500/40",
    highlight: "bg-slate-700/35 border-b-2 border-dashed border-slate-400 text-slate-200",
    dot: "bg-slate-400",
  },
  "No Fallacy": {
    label: "No Fallacy",
    badge: "bg-emerald-500/15 text-emerald-300 border-emerald-500/30",
    highlight: "bg-emerald-500/10 border-b border-emerald-500/40 text-slate-200",
    dot: "bg-emerald-400",
  },
};

export const LogicalFallacyPanel: React.FC<LogicalFallacyPanelProps> = ({
  originalText,
  initialData = null,
  onDataLoaded,
}) => {
  const [data, setData] = useState<FallacyDetectResponse | null>(initialData);
  const [isLoading, setIsLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [selectedId, setSelectedId] = useState<string | null>(null);
  const [labelFilter, setLabelFilter] = useState<string>("all");

  const runDetection = async () => {
    setIsLoading(true);
    setError(null);
    try {
      const res = await detectFallacies(originalText);
      setData(res);
      const firstFlagged = res.detections.find(
        (d) => d.label !== "No Fallacy"
      );
      setSelectedId(firstFlagged?.id ?? res.detections[0]?.id ?? null);
      onDataLoaded?.(res);
    } catch (err: any) {
      setError(err.message || "Failed to run logical fallacy detection.");
    } finally {
      setIsLoading(false);
    }
  };

  useEffect(() => {
    if (initialData && initialData.original_text === originalText) {
      setData(initialData);
      const firstFlagged = initialData.detections.find(
        (d) => d.label !== "No Fallacy"
      );
      setSelectedId(firstFlagged?.id ?? initialData.detections[0]?.id ?? null);
      setError(null);
      setIsLoading(false);
      return;
    }
    setData(null);
    setSelectedId(null);
    runDetection();
  }, [originalText, initialData]);

  if (isLoading) {
    return (
      <div className="py-16 text-center space-y-3">
        <Loader2 className="w-7 h-7 animate-spin text-indigo-400 mx-auto" />
        <p className="text-sm text-slate-300 font-medium">
          Evaluating passages for logical fallacies...
        </p>
        <p className="text-xs text-slate-500">
          Checking Ad Hominem, False Dilemma, and Straw Man with surrounding context
        </p>
      </div>
    );
  }

  if (error) {
    return (
      <div className="p-5 rounded-xl bg-rose-500/10 border border-rose-500/30 text-rose-300 text-xs space-y-3">
        <div className="flex items-start space-x-2.5">
          <ShieldAlert className="w-4 h-4 text-rose-400 flex-shrink-0 mt-0.5" />
          <div>
            <p className="font-semibold">Logical Fallacy Detection Error</p>
            <p className="mt-1 text-rose-200/80">{error}</p>
          </div>
        </div>
        <button
          onClick={runDetection}
          className="px-3 py-1.5 rounded-lg bg-slate-800 hover:bg-slate-700 text-slate-200 inline-flex items-center space-x-1.5 border border-slate-700"
        >
          <RefreshCw className="w-3.5 h-3.5" />
          <span>Retry Fallacy Check</span>
        </button>
      </div>
    );
  }

  if (!data) return null;

  const filtered =
    labelFilter === "all"
      ? data.detections
      : data.detections.filter((d) => d.label === labelFilter);

  const renderHighlightedPassage = () => {
    const sorted = [...data.detections].sort((a, b) => a.start - b.start);
    const nodes: React.ReactNode[] = [];
    let cursor = 0;

    sorted.forEach((det: FallacyDetection) => {
      if (det.start < cursor || det.end > originalText.length || det.start >= det.end) {
        return;
      }
      if (det.start > cursor) {
        nodes.push(
          <span key={`plain-${cursor}-${det.start}`} className="text-slate-400">
            {originalText.slice(cursor, det.start)}
          </span>
        );
      }

      const style = FALLACY_STYLES[det.label] ?? FALLACY_STYLES.Uncertain;
      const isSelected = selectedId === det.id;

      nodes.push(
        <mark
          key={det.id}
          onClick={() => setSelectedId(det.id)}
          className={`${style.highlight} px-1 py-0.5 rounded cursor-pointer transition-all ${
            isSelected ? "ring-2 ring-white/70 shadow-md" : "hover:opacity-90"
          }`}
          title={`${style.label} (${det.granularity}, ${Math.round(det.confidence * 100)}%)`}
        >
          {originalText.slice(det.start, det.end)}
          <span className="ml-1.5 px-1.5 py-0.2 rounded bg-slate-950/90 text-[10px] font-sans uppercase tracking-wide border border-slate-700/80 text-slate-200">
            {style.label}
          </span>
        </mark>
      );

      cursor = det.end;
    });

    if (cursor < originalText.length) {
      nodes.push(
        <span key={`plain-${cursor}-end`} className="text-slate-400">
          {originalText.slice(cursor)}
        </span>
      );
    }

    return <div className="whitespace-pre-wrap text-sm leading-relaxed">{nodes}</div>;
  };

  return (
    <div className="space-y-4">
      <div className="p-3 rounded-xl bg-indigo-500/10 border border-indigo-500/20 text-xs text-indigo-200 flex items-start space-x-2.5">
        <Info className="w-4 h-4 text-indigo-400 flex-shrink-0 mt-0.5" />
        <div>
          <span className="font-medium">{data.disclaimer}</span>
          <span className="ml-2 text-[10px] font-mono text-indigo-300/80">
            ({data.model_version})
          </span>
        </div>
      </div>

      {/* Filter Badges */}
      <div className="flex flex-wrap gap-2 text-xs">
        <button
          onClick={() => setLabelFilter("all")}
          className={`px-2.5 py-1 rounded-lg border transition-colors ${
            labelFilter === "all"
              ? "bg-indigo-600 text-white border-indigo-500"
              : "bg-slate-900 text-slate-300 border-slate-800 hover:border-slate-700"
          }`}
        >
          All ({data.summary.total_units})
        </button>
        {(
          [
            ["Ad Hominem", data.summary.ad_hominem],
            ["False Dilemma", data.summary.false_dilemma],
            ["Straw Man", data.summary.straw_man],
            ["Uncertain", data.summary.uncertain],
            ["No Fallacy", data.summary.no_fallacy],
          ] as [string, number][]
        ).map(([lbl, count]) => {
          const style = FALLACY_STYLES[lbl];
          return (
            <button
              key={lbl}
              onClick={() => setLabelFilter(labelFilter === lbl ? "all" : lbl)}
              className={`px-2.5 py-1 rounded-lg border flex items-center space-x-1.5 transition-all ${
                labelFilter === lbl
                  ? "ring-1 ring-white/60 " + style.badge
                  : style.badge + " opacity-85 hover:opacity-100"
              }`}
            >
              <span className={`w-1.5 h-1.5 rounded-full ${style.dot}`} />
              <span>
                {style.label} ({count})
              </span>
            </button>
          );
        })}
      </div>

      {/* Highlighted Source Text */}
      <div className="p-4 rounded-xl bg-slate-900/70 border border-slate-800 max-h-[240px] overflow-y-auto">
        {data.detections.length > 0 ? (
          renderHighlightedPassage()
        ) : (
          <p className="text-xs text-slate-500">No text passages to evaluate.</p>
        )}
      </div>

      {/* Per-Unit Fallacy Cards */}
      <div className="space-y-2.5 max-h-[300px] overflow-y-auto pr-1">
        {filtered.map((det) => {
          const style = FALLACY_STYLES[det.label] ?? FALLACY_STYLES.Uncertain;
          const isSelected = selectedId === det.id;
          const exactSource =
            det.start >= 0 && det.end <= originalText.length
              ? originalText.slice(det.start, det.end)
              : det.text;

          return (
            <div
              key={det.id}
              onClick={() => setSelectedId(det.id)}
              className={`p-3.5 rounded-xl border cursor-pointer transition-all text-left ${
                isSelected
                  ? "bg-slate-800/90 border-indigo-500 ring-1 ring-indigo-500"
                  : "bg-slate-900/50 border-slate-800 hover:border-slate-700"
              }`}
            >
              <div className="flex items-center justify-between gap-2">
                <div className="flex flex-wrap items-center gap-2">
                  <span
                    className={`text-[11px] font-semibold px-2 py-0.5 rounded-md border flex items-center space-x-1.5 ${style.badge}`}
                  >
                    <span className={`w-1.5 h-1.5 rounded-full ${style.dot}`} />
                    <span>{style.label}</span>
                  </span>
                  <span className="text-[10px] px-1.5 py-0.5 rounded bg-slate-950 text-slate-400 border border-slate-800">
                    {det.granularity === "argument" ? "2-sentence argument" : "sentence"}
                  </span>
                  <span className="text-[10px] font-mono text-slate-500">
                    [{det.start}:{det.end}]
                  </span>
                </div>
                <span className="text-[11px] text-slate-400">
                  Conf:{" "}
                  <span className="font-semibold text-slate-200">
                    {Math.round(det.confidence * 100)}%
                  </span>
                </span>
              </div>

              <p className="mt-2 text-xs text-slate-100 leading-relaxed">
                "{exactSource}"
              </p>

              {det.surrounding_context && (
                <p className="mt-1.5 text-[11px] text-slate-400 leading-relaxed">
                  <span className="text-slate-500 font-medium">Context:</span>{" "}
                  {det.surrounding_context}
                </p>
              )}

              <div className="mt-2 flex items-start space-x-1.5 text-[11px] text-slate-400">
                {det.abstained ? (
                  <HelpCircle className="w-3.5 h-3.5 text-slate-400 flex-shrink-0 mt-0.5" />
                ) : det.label === "No Fallacy" ? (
                  <CheckCircle2 className="w-3.5 h-3.5 text-emerald-400 flex-shrink-0 mt-0.5" />
                ) : (
                  <Scale className="w-3.5 h-3.5 text-amber-400 flex-shrink-0 mt-0.5" />
                )}
                <span>{det.explanation}</span>
              </div>
            </div>
          );
        })}
      </div>
    </div>
  );
};
