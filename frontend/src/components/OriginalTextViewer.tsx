import React from 'react';
import { DetectedSpan } from "../types";
import { getTechniqueColors } from "../utils/techniqueColors";

interface OriginalTextViewerProps {
  text: string;
  detections: DetectedSpan[];
  selectedSpanIndex: number | null;
  onSelectSpan: (index: number) => void;
}

export const OriginalTextViewer: React.FC<OriginalTextViewerProps> = ({
  text,
  detections,
  selectedSpanIndex,
  onSelectSpan,
}) => {
  if (!detections || detections.length === 0) {
    return <div className="whitespace-pre-wrap text-slate-300 text-sm leading-relaxed">{text}</div>;
  }

  // Sort detections by start offset
  const sorted = detections.map((det, idx) => ({ ...det, originalIndex: idx })).sort((a, b) => a.start - b.start);
  const elements = [];
  let lastIndex = 0;

  sorted.forEach((det, sortedIdx) => {
    const idx = det.originalIndex;
    if (det.start < lastIndex || det.end > text.length || det.start >= det.end) {
      return;
    }

    if (det.start > lastIndex) {
      elements.push(
        <span key={`text-${lastIndex}-${det.start}`} className="text-slate-300">
          {text.substring(lastIndex, det.start)}
        </span>
      );
    }

    const isSelected = selectedSpanIndex === idx;
    const techColors = getTechniqueColors(det.technique);
    const displayName = det.technique ? det.technique.replace(/[_,-]/g, " ") : "Technique";

    const highlightClass = isSelected
      ? "bg-amber-500/50 border-b-2 border-amber-400 text-amber-100 font-medium px-1.5 py-0.5 rounded cursor-pointer transition-all shadow-md ring-1 ring-amber-400/50"
      : `${techColors.bg} border-b-2 ${techColors.border} ${techColors.text} hover:opacity-90 px-1.5 py-0.5 rounded cursor-pointer transition-all font-medium shadow-xs`;

    const confPct = Math.round((det.technique_confidence ?? det.detection_confidence ?? 0) * 100);

    elements.push(
      <mark
        key={`span-${idx}-${det.start}`}
        onClick={() => onSelectSpan(idx)}
        className={highlightClass}
        title={`${displayName} (${confPct}%)`}
      >
        {text.substring(det.start, det.end)}
        <span className="inline-flex items-center space-x-1 ml-1.5 px-1.5 py-0.2 rounded bg-slate-900/90 text-indigo-300 font-sans text-[10px] uppercase font-semibold border border-indigo-500/30">
          <span className={`w-1 h-1 rounded-full ${techColors.dotBg}`} />
          <span>{displayName}</span>
        </span>
      </mark>
    );

    lastIndex = det.end;
  });

  if (lastIndex < text.length) {
    elements.push(
      <span key={`text-${lastIndex}-end`} className="text-slate-300">
        {text.substring(lastIndex)}
      </span>
    );
  }

  return <div className="whitespace-pre-wrap text-sm leading-relaxed tracking-wide">{elements}</div>;
};
