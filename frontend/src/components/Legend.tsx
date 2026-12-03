import React from "react";
import { ALL_TECHNIQUES, getTechniqueColors } from "../utils/techniqueColors";

interface LegendProps {
  activeTechniques?: string[];
}

export const Legend: React.FC<LegendProps> = ({ activeTechniques }) => {
  const techniquesToShow =
    activeTechniques && activeTechniques.length > 0 ? activeTechniques : ALL_TECHNIQUES;

  return (
    <div className="flex flex-wrap items-center gap-1.5 mb-4 p-3 rounded-md bg-[#FAF8F4] border border-[#E4DFD5] text-[11px]">
      <span className="font-semibold text-[#57534E] mr-1">
        Techniques ({techniquesToShow.length}):
      </span>
      {techniquesToShow.map((tech) => {
        const colors = getTechniqueColors(tech);
        const displayName = tech.replace(/[_,-]/g, " ");
        return (
          <span
            key={tech}
            className={`px-2 py-0.5 rounded border ${colors.badge} inline-flex items-center space-x-1.5`}
            title={tech}
          >
            <span className={`w-1.5 h-1.5 rounded-sm ${colors.dotBg} flex-shrink-0`} />
            <span className="font-medium">{displayName}</span>
          </span>
        );
      })}
    </div>
  );
};
