import React from 'react';
import { DetectedSpan } from "../types";
import { getTechniqueColors } from "../utils/techniqueColors";

interface TechniqueListProps {
  detections: DetectedSpan[];
  selectedSpanIndex: number | null;
  onSelectSpan: (index: number) => void;
}

export const TechniqueList: React.FC<TechniqueListProps> = ({
  detections,
  selectedSpanIndex,
  onSelectSpan,
}) => {
  if (!detections || detections.length === 0) {
    return (
      <div className="text-center py-12 text-slate-500 text-sm bg-slate-950/40 rounded-xl border border-slate-900">
        No manipulative rhetorical techniques detected in this passage.
      </div>
    );
  }

  return (
    <div className="space-y-3.5">
      {detections.map((det, idx) => {
        const isSelected = selectedSpanIndex === idx;
        const detConfPct = Math.round((det.detection_confidence ?? 0) * 100);
        const techConfPct = Math.round((det.technique_confidence ?? 0) * 100);
        const techColors = getTechniqueColors(det.technique);
        const displayName = det.technique ? det.technique.replace(/[_,-]/g, " ") : "Unknown";

        return (
          <div
            key={idx}
            onClick={() => onSelectSpan(idx)}
            className={`p-4 rounded-xl border transition-all cursor-pointer text-left ${
              isSelected
                ? 'bg-slate-800/90 border-indigo-500 ring-1 ring-indigo-500 shadow-lg shadow-indigo-500/15 scale-[1.01]'
                : 'bg-slate-950/70 border-slate-800 hover:border-slate-700 hover:bg-slate-900/60'
            }`}
          >
            <div className="flex items-start justify-between gap-2">
              <span className={`text-xs font-semibold px-2.5 py-1 rounded-lg border flex items-center space-x-1.5 ${techColors.badge}`}>
                <span className={`w-1.5 h-1.5 rounded-full ${techColors.dotBg}`} />
                <span>{displayName}</span>
              </span>
              <div className="flex flex-col items-end text-[10px] text-slate-400 space-y-0.5">
                <div>Detection Conf: <span className="font-semibold text-slate-200">{detConfPct}%</span></div>
                <div>Technique Conf: <span className="font-semibold text-slate-200">{techConfPct}%</span></div>
              </div>
            </div>

            <div className="mt-3">
              <span className="text-[11px] text-slate-400 font-medium block mb-1">Detected Span:</span>
              <p className="text-xs font-medium text-amber-200/95 bg-amber-500/10 border border-amber-500/25 p-2.5 rounded-lg italic leading-relaxed">
                "{det.text}"
              </p>
            </div>

            <div className="mt-3">
              <span className="text-[11px] text-slate-400 font-medium block mb-1">Explanation:</span>
              <p className="text-xs text-slate-300 leading-relaxed">
                {det.explanation}
              </p>
            </div>
          </div>
        );
      })}
    </div>
  );
};
