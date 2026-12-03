import React, { useEffect, useRef } from "react";
import { ArrowUpRight, ChevronLeft, ChevronRight } from "lucide-react";
import { DetectedSpan } from "../types";
import { getTechniqueColors } from "../utils/techniqueColors";

interface TechniqueListProps {
  detections: DetectedSpan[];
  selectedSpanIndex: number | null;
  onSelectSpan: (index: number) => void;
  onJumpToText: (index: number) => void;
}

function formatProviderLabel(provider?: string | null): string {
  if (!provider) return "Saved record";
  return provider;
}

export const TechniqueList: React.FC<TechniqueListProps> = ({
  detections,
  selectedSpanIndex,
  onSelectSpan,
  onJumpToText,
}) => {
  const indexItemRefs = useRef<Record<number, HTMLButtonElement | null>>({});

  useEffect(() => {
    if (selectedSpanIndex === null) return;
    const el = indexItemRefs.current[selectedSpanIndex];
    if (el) {
      el.scrollIntoView({ behavior: "auto", block: "nearest" });
    }
  }, [selectedSpanIndex]);

  if (!detections || detections.length === 0) {
    return (
      <div className="p-6 rounded-md bg-[#FAF8F4] border border-[#E4DFD5] text-xs text-[#57534E] text-center">
        No manipulative rhetorical spans detected in this passage.
      </div>
    );
  }

  const activeIdx =
    selectedSpanIndex !== null && selectedSpanIndex >= 0 && selectedSpanIndex < detections.length
      ? selectedSpanIndex
      : 0;
  const activeDet = detections[activeIdx];
  const detConfPct = Math.round((activeDet.detection_confidence ?? 0) * 100);
  const techConfPct = Math.round((activeDet.technique_confidence ?? 0) * 100);
  const activeColors = getTechniqueColors(activeDet.technique);
  const activeDisplayName = activeDet.technique
    ? activeDet.technique.replace(/[_,-]/g, " ")
    : "Unknown";

  return (
    <div className="space-y-4">
      {/* Contextual Selected Span Inspector */}
      <div
        className="p-4 rounded-md border border-[#D6CFC2] bg-[#FAF8F4] space-y-3"
        data-testid="contextual-span-inspector"
      >
        <div className="flex items-center justify-between gap-2 pb-2 border-b border-[#E4DFD5]">
          <span className="text-[11px] font-semibold uppercase tracking-wide text-[#57534E]">
            Span {activeIdx + 1} of {detections.length}
          </span>
          <div className="flex items-center gap-1">
            <button
              type="button"
              onClick={() => onJumpToText(Math.max(0, activeIdx - 1))}
              disabled={activeIdx === 0}
              className="p-1 rounded border border-[#D6CFC2] bg-white hover:bg-[#F3EFE7] disabled:opacity-40 text-[#18181B] cursor-pointer"
              aria-label="Previous span"
              title="Previous span"
            >
              <ChevronLeft className="w-3.5 h-3.5" />
            </button>
            <button
              type="button"
              onClick={() => onJumpToText(Math.min(detections.length - 1, activeIdx + 1))}
              disabled={activeIdx === detections.length - 1}
              className="p-1 rounded border border-[#D6CFC2] bg-white hover:bg-[#F3EFE7] disabled:opacity-40 text-[#18181B] cursor-pointer"
              aria-label="Next span"
              title="Next span"
            >
              <ChevronRight className="w-3.5 h-3.5" />
            </button>
          </div>
        </div>

        <div className="flex flex-wrap items-center justify-between gap-2">
          <span
            className={`text-xs font-semibold px-2.5 py-1 rounded border inline-flex items-center space-x-1.5 ${activeColors.badge}`}
          >
            <span className={`w-1.5 h-1.5 rounded-sm ${activeColors.dotBg}`} />
            <span>{activeDisplayName}</span>
          </span>
          <span className="text-[11px] text-[#57534E] font-mono">
            [{activeDet.start}:{activeDet.end}]
          </span>
        </div>

        <div className="grid grid-cols-2 gap-2 text-[11px] text-[#57534E]">
          <div className="px-2.5 py-1.5 rounded bg-white border border-[#EAE5DC]">
            Span conf: <span className="font-semibold text-[#18181B]">{detConfPct}%</span>
          </div>
          <div className="px-2.5 py-1.5 rounded bg-white border border-[#EAE5DC]">
            Label conf: <span className="font-semibold text-[#18181B]">{techConfPct}%</span>
          </div>
        </div>

        <div>
          <span className="text-[11px] font-medium text-[#57534E] block mb-1">
            Matched Wording
          </span>
          <p className="font-serif text-sm text-[#18181B] bg-white border border-[#E4DFD5] p-2.5 rounded leading-relaxed">
            "{activeDet.text}"
          </p>
        </div>

        <div>
          <div className="flex flex-wrap items-center justify-between gap-2 mb-1">
            <span className="text-[11px] font-medium text-[#57534E]">Explanation</span>
            <span
              className="text-[10px] font-mono px-1.5 py-0.5 rounded border border-[#D6CFC2] bg-white text-[#57534E]"
              data-testid="span-explanation-provider"
            >
              {formatProviderLabel(activeDet.explanation_provider)}
            </span>
          </div>
          <p className="text-xs text-[#27272A] leading-relaxed">{activeDet.explanation}</p>
        </div>

        <button
          type="button"
          onClick={() => onJumpToText(activeIdx)}
          className="w-full py-1.5 px-3 rounded-md border border-[#C8D5E3] bg-[#EEF3F8] hover:bg-[#E2EBF4] text-[#1E3A5F] text-xs font-medium inline-flex items-center justify-center gap-1.5 cursor-pointer"
        >
          <ArrowUpRight className="w-3.5 h-3.5" />
          <span>Focus in Article</span>
        </button>
      </div>

      {/* Compact Span Index */}
      <div>
        <h4 className="text-[11px] font-semibold uppercase tracking-wide text-[#57534E] mb-2">
          All Flagged Spans
        </h4>
        <div className="max-h-[260px] overflow-y-auto border border-[#E4DFD5] rounded-md divide-y divide-[#EAE5DC] bg-white">
          {detections.map((det, idx) => {
            const isSelected = activeIdx === idx;
            const colors = getTechniqueColors(det.technique);
            const label = det.technique ? det.technique.replace(/[_,-]/g, " ") : "Unknown";
            return (
              <button
                key={`${det.start}-${idx}`}
                ref={(el) => {
                  indexItemRefs.current[idx] = el;
                }}
                type="button"
                onClick={() => {
                  onSelectSpan(idx);
                  onJumpToText(idx);
                }}
                className={`w-full text-left px-3 py-2.5 text-xs transition-colors cursor-pointer ${
                  isSelected
                    ? "bg-[#EEF3F8] border-l-2 border-l-[#1E3A5F]"
                    : "hover:bg-[#FAF8F4]"
                }`}
              >
                <div className="flex items-center justify-between gap-2">
                  <span className="inline-flex items-center gap-1.5 font-medium text-[#18181B] truncate">
                    <span className={`w-2 h-2 rounded-sm flex-shrink-0 ${colors.dotBg}`} />
                    <span className="truncate">{label}</span>
                  </span>
                  <span className="text-[10px] font-mono text-[#78716C] flex-shrink-0">
                    #{idx + 1}
                  </span>
                </div>
                <p className="font-serif text-[12px] text-[#57534E] truncate mt-0.5">
                  "{det.text}"
                </p>
              </button>
            );
          })}
        </div>
      </div>
    </div>
  );
};
