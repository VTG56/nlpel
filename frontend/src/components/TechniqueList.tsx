import React from 'react';
import { DetectedSpan } from "../types";
import { getTechniqueColors } from "./Legend";
import { AlertCircle, ChevronRight, HelpCircle } from 'lucide-react';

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
      <div className="text-center py-8 text-slate-500 text-sm">
        No manipulative rhetorical techniques detected in this passage.
      </div>
    );
  }

  return (
    <div className="space-y-3">
      {detections.map((det, idx) => {
        const isSelected = selectedSpanIndex === idx;
        const detConfPct = Math.round((det.detection_confidence ?? 0) * 100);
        const techConfPct = Math.round((det.technique_confidence ?? 0) * 100);
        const techColors = getTechniqueColors(det.technique);

        return (
          <div
            key={idx}
            onClick={() => onSelectSpan(idx)}
            className={`p-4 rounded-xl border transition-all cursor-pointer text-left ${
              isSelected
                ? 'bg-slate-800/90 border-indigo-500 shadow-lg shadow-indigo-500/10'
                : 'bg-slate-950/60 border-slate-800 hover:border-slate-700 hover:bg-slate-900/40'
            }`}
          >
            <div className="flex items-start justify-between gap-2">
              <span className={`text-xs font-semibold px-2.5 py-1 rounded-lg border ${techColors.badge}`}>
                {det.technique}
              </span>
              <div className="flex flex-col items-end text-[10px] text-slate-400 space-y-0.5">
                <div>Detection Conf: <span className="font-semibold text-slate-200">{detConfPct}%</span></div>
                <div>Technique Conf: <span className="font-semibold text-slate-200">{techConfPct}%</span></div>
              </div>
            </div>

            <div className="mt-2.5">
              <span className="text-xs text-slate-500 block mb-1">Detected Span:</span>
              <p className="text-xs font-medium text-amber-200/90 bg-amber-500/10 border border-amber-500/20 p-2 rounded-lg italic">
                "{det.text}"
              </p>
            </div>

            <div className="mt-2.5">
              <span className="text-xs text-slate-500 block mb-0.5">Explanation:</span>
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
