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
    badge: "bg-rose-50 text-rose-900 border-rose-300",
    highlight: "bg-rose-50 border-b-2 border-rose-700 text-[#18181B]",
    dot: "bg-rose-700",
  },
  "False Dilemma": {
    label: "False Dilemma",
    badge: "bg-amber-50 text-amber-900 border-amber-300",
    highlight: "bg-amber-50 border-b-2 border-amber-700 text-[#18181B]",
    dot: "bg-amber-700",
  },
  "Straw Man": {
    label: "Straw Man",
    badge: "bg-violet-50 text-violet-900 border-violet-300",
    highlight: "bg-violet-50 border-b-2 border-violet-700 text-[#18181B]",
    dot: "bg-violet-700",
  },
  Uncertain: {
    label: "Uncertain",
    badge: "bg-stone-100 text-stone-800 border-stone-300",
    highlight: "bg-stone-100 border-b-2 border-dashed border-stone-500 text-[#18181B]",
    dot: "bg-stone-600",
  },
  "No Fallacy": {
    label: "No Fallacy",
    badge: "bg-emerald-50 text-emerald-900 border-emerald-300",
    highlight: "bg-emerald-50/70 border-b border-emerald-600 text-[#18181B]",
    dot: "bg-emerald-700",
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
      const firstFlagged = res.detections.find((d) => d.label !== "No Fallacy");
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
        <Loader2 className="w-6 h-6 animate-spin text-[#1E3A5F] mx-auto" />
        <p className="text-sm text-[#18181B] font-medium">
          Evaluating passages for logical fallacies...
        </p>
        <p className="text-xs text-[#57534E]">
          Checking Ad Hominem, False Dilemma, and Straw Man with surrounding context
        </p>
      </div>
    );
  }

  if (error) {
    return (
      <div
        role="alert"
        className="p-4 rounded-md bg-rose-50 border border-rose-300 text-rose-950 text-xs space-y-3"
      >
        <div className="flex items-start space-x-2.5">
          <ShieldAlert className="w-4 h-4 text-rose-700 flex-shrink-0 mt-0.5" />
          <div>
            <p className="font-semibold">Logical Fallacy Detection Error</p>
            <p className="mt-1 text-rose-900">{error}</p>
          </div>
        </div>
        <button
          type="button"
          onClick={runDetection}
          className="px-3 py-1.5 rounded border border-[#D6CFC2] bg-white hover:bg-[#FAF8F4] text-[#18181B] inline-flex items-center space-x-1.5 cursor-pointer"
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
          <span key={`plain-${cursor}-${det.start}`} className="text-[#18181B]">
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
          className={`${style.highlight} px-1 py-0.5 rounded-sm cursor-pointer ${
            isSelected ? "ring-2 ring-[#1E3A5F]" : "hover:brightness-95"
          }`}
          title={`${style.label} (${det.granularity}, ${Math.round(det.confidence * 100)}%)`}
        >
          {originalText.slice(det.start, det.end)}
          <span className="ml-1.5 px-1.5 py-0.5 rounded bg-white text-[10px] font-sans uppercase tracking-wide border border-[#D6CFC2] text-[#18181B] font-semibold">
            {style.label}
          </span>
        </mark>
      );

      cursor = det.end;
    });

    if (cursor < originalText.length) {
      nodes.push(
        <span key={`plain-${cursor}-end`} className="text-[#18181B]">
          {originalText.slice(cursor)}
        </span>
      );
    }

    return (
      <div className="whitespace-pre-wrap font-serif text-[16px] leading-[1.8]">
        {nodes}
      </div>
    );
  };

  return (
    <div className="space-y-5">
      <div className="p-3 rounded-md bg-[#EEF3F8] border border-[#C8D5E3] text-xs text-[#1E3A5F] flex items-start space-x-2.5">
        <Info className="w-4 h-4 text-[#1E3A5F] flex-shrink-0 mt-0.5" />
        <div>
          <span className="font-medium">{data.disclaimer}</span>
          <span className="ml-2 text-[11px] font-mono text-[#57534E]">
            ({data.model_version})
          </span>
        </div>
      </div>

      {/* Filter Badges */}
      <div className="flex flex-wrap gap-2 text-xs">
        <button
          type="button"
          onClick={() => setLabelFilter("all")}
          className={`px-2.5 py-1 rounded border cursor-pointer ${
            labelFilter === "all"
              ? "bg-[#1E3A5F] text-white border-[#1E3A5F]"
              : "bg-white text-[#18181B] border-[#D6CFC2] hover:bg-[#FAF8F4]"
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
              type="button"
              onClick={() => setLabelFilter(labelFilter === lbl ? "all" : lbl)}
              className={`px-2.5 py-1 rounded border inline-flex items-center space-x-1.5 cursor-pointer ${
                labelFilter === lbl
                  ? "ring-2 ring-[#1E3A5F] " + style.badge
                  : style.badge + " hover:brightness-95"
              }`}
            >
              <span className={`w-1.5 h-1.5 rounded-sm ${style.dot}`} />
              <span>
                {style.label} ({count})
              </span>
            </button>
          );
        })}
      </div>

      {/* Side-by-Side Passage & Evaluated Fallacy Units */}
      <div className="grid grid-cols-1 lg:grid-cols-12 gap-5">
        <div className="lg:col-span-7 p-5 rounded-md bg-white border border-[#E4DFD5] max-h-[540px] overflow-y-auto">
          <h4 className="text-xs font-semibold uppercase tracking-wide text-[#57534E] mb-3 pb-2 border-b border-[#EAE5DC]">
            Source Text by Evaluated Unit
          </h4>
          {data.detections.length > 0 ? (
            renderHighlightedPassage()
          ) : (
            <p className="text-xs text-[#57534E]">No text passages to evaluate.</p>
          )}
        </div>

        <div className="lg:col-span-5 space-y-2.5 max-h-[540px] overflow-y-auto pr-1">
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
                className={`p-3.5 rounded-md border cursor-pointer text-left ${
                  isSelected
                    ? "bg-[#FAF8F4] border-[#1E3A5F] ring-1 ring-[#1E3A5F]"
                    : "bg-white border-[#E4DFD5] hover:border-[#C8C0B2]"
                }`}
              >
                <div className="flex items-center justify-between gap-2">
                  <div className="flex flex-wrap items-center gap-1.5">
                    <span
                      className={`text-[11px] font-semibold px-2 py-0.5 rounded border inline-flex items-center space-x-1.5 ${style.badge}`}
                    >
                      <span className={`w-1.5 h-1.5 rounded-sm ${style.dot}`} />
                      <span>{style.label}</span>
                    </span>
                    <span className="text-[10px] px-1.5 py-0.5 rounded bg-[#FAF8F4] text-[#57534E] border border-[#E4DFD5]">
                      {det.granularity === "argument" ? "2-sentence argument" : "sentence"}
                    </span>
                    <span className="text-[10px] font-mono text-[#78716C]">
                      [{det.start}:{det.end}]
                    </span>
                  </div>
                  <span className="text-[11px] text-[#57534E]">
                    Conf:{" "}
                    <span className="font-semibold text-[#18181B]">
                      {Math.round(det.confidence * 100)}%
                    </span>
                  </span>
                </div>

                <p className="mt-2 font-serif text-sm text-[#18181B] leading-relaxed">
                  "{exactSource}"
                </p>

                {det.surrounding_context && (
                  <p className="mt-1.5 text-[11px] text-[#57534E] leading-relaxed">
                    <span className="font-medium text-[#18181B]">Context:</span>{" "}
                    {det.surrounding_context}
                  </p>
                )}

                <div className="mt-2 flex items-start space-x-1.5 text-[11px] text-[#57534E]">
                  {det.abstained ? (
                    <HelpCircle className="w-3.5 h-3.5 text-[#57534E] flex-shrink-0 mt-0.5" />
                  ) : det.label === "No Fallacy" ? (
                    <CheckCircle2 className="w-3.5 h-3.5 text-emerald-700 flex-shrink-0 mt-0.5" />
                  ) : (
                    <Scale className="w-3.5 h-3.5 text-amber-700 flex-shrink-0 mt-0.5" />
                  )}
                  <span>{det.explanation}</span>
                </div>
              </div>
            );
          })}
        </div>
      </div>
    </div>
  );
};
