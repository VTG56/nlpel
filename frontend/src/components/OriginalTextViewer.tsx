import React, { useEffect, useRef } from "react";
import { DetectedSpan } from "../types";
import { getTechniqueColors } from "../utils/techniqueColors";

interface OriginalTextViewerProps {
  text: string;
  detections: DetectedSpan[];
  selectedSpanIndex: number | null;
  jumpRequestToken?: number;
  onSelectSpan: (index: number) => void;
}

export const OriginalTextViewer: React.FC<OriginalTextViewerProps> = ({
  text,
  detections,
  selectedSpanIndex,
  jumpRequestToken = 0,
  onSelectSpan,
}) => {
  const spanRefs = useRef<Record<number, HTMLElement | null>>({});

  useEffect(() => {
    if (selectedSpanIndex === null || jumpRequestToken === 0) return;
    const el = spanRefs.current[selectedSpanIndex];
    if (el) {
      el.scrollIntoView({ behavior: "auto", block: "center" });
      el.focus({ preventScroll: true });
    }
  }, [jumpRequestToken, selectedSpanIndex]);

  if (!detections || detections.length === 0) {
    return (
      <div className="whitespace-pre-wrap font-serif text-[16.5px] leading-[1.8] text-[#18181B]">
        {text}
      </div>
    );
  }

  const sorted = detections
    .map((det, idx) => ({ ...det, originalIndex: idx }))
    .sort((a, b) => a.start - b.start);
  const elements: React.ReactNode[] = [];
  let lastIndex = 0;

  sorted.forEach((det) => {
    const idx = det.originalIndex;
    if (det.start < lastIndex || det.end > text.length || det.start >= det.end) {
      return;
    }

    if (det.start > lastIndex) {
      elements.push(
        <span key={`text-${lastIndex}-${det.start}`} className="text-[#18181B]">
          {text.substring(lastIndex, det.start)}
        </span>
      );
    }

    const isSelected = selectedSpanIndex === idx;
    const techColors = getTechniqueColors(det.technique);
    const displayName = det.technique ? det.technique.replace(/[_,-]/g, " ") : "Technique";
    const confPct = Math.round((det.technique_confidence ?? det.detection_confidence ?? 0) * 100);

    const highlightClass = isSelected
      ? "bg-amber-100 border-b-2 border-[#1E3A5F] text-[#18181B] px-1 py-0.5 rounded-sm cursor-pointer ring-2 ring-[#1E3A5F]"
      : `${techColors.bg} border-b-2 ${techColors.border} ${techColors.text} hover:brightness-95 px-1 py-0.5 rounded-sm cursor-pointer`;

    elements.push(
      <mark
        key={`span-${idx}-${det.start}`}
        ref={(el) => {
          spanRefs.current[idx] = el;
        }}
        data-span-index={idx}
        tabIndex={0}
        role="button"
        aria-pressed={isSelected}
        onClick={() => onSelectSpan(idx)}
        onKeyDown={(e) => {
          if (e.key === "Enter" || e.key === " ") {
            e.preventDefault();
            onSelectSpan(idx);
          }
        }}
        className={highlightClass}
        title={`${displayName} (${confPct}%)`}
      >
        {text.substring(det.start, det.end)}
        <span className="inline-flex items-center space-x-1 ml-1.5 px-1.5 py-0.5 rounded border bg-white text-[#18181B] border-[#D6CFC2] font-sans text-[10px] font-semibold uppercase tracking-wide align-middle">
          <span className={`w-1.5 h-1.5 rounded-sm ${techColors.dotBg}`} />
          <span>{displayName}</span>
        </span>
      </mark>
    );

    lastIndex = det.end;
  });

  if (lastIndex < text.length) {
    elements.push(
      <span key={`text-${lastIndex}-end`} className="text-[#18181B]">
        {text.substring(lastIndex)}
      </span>
    );
  }

  return (
    <div className="whitespace-pre-wrap font-serif text-[16.5px] leading-[1.8] text-[#18181B]">
      {elements}
    </div>
  );
};
