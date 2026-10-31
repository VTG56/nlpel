import React from 'react';
import { ALL_TECHNIQUES, getTechniqueColors } from '../utils/techniqueColors';

export const Legend: React.FC = () => {
  return (
    <div className="flex flex-wrap items-center gap-2 mb-4 p-3.5 rounded-xl bg-slate-900/80 border border-slate-800 text-xs shadow-inner">
      <span className="font-semibold text-slate-300 mr-1 flex items-center gap-1">
        <span>Technique Legend</span>
        <span className="text-[10px] text-indigo-400 font-normal">({ALL_TECHNIQUES.length} classes)</span>:
      </span>
      {ALL_TECHNIQUES.map((tech) => {
        const colors = getTechniqueColors(tech);
        const displayName = tech.replace(/[_,-]/g, " ");
        return (
          <div
            key={tech}
            className={`px-2.5 py-1 rounded-lg border ${colors.bg} ${colors.border} ${colors.text} flex items-center space-x-1.5 shadow-sm transition-all hover:scale-[1.02]`}
            title={tech}
          >
            <span className={`w-2 h-2 rounded-full ${colors.dotBg} flex-shrink-0`} />
            <span className="font-medium">{displayName}</span>
          </div>
        );
      })}
    </div>
  );
};
