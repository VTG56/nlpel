import React from 'react';

const TECHNIQUE_COLORS: Record<string, { bg: string; border: string; text: string }> = {
  "Loaded Language": { bg: "bg-indigo-500/20", border: "border-indigo-400", text: "text-indigo-200" },
  "Name Calling/Labeling": { bg: "bg-rose-500/20", border: "border-rose-400", text: "text-rose-200" },
  "Exaggeration/Minimisation": { bg: "bg-amber-500/20", border: "border-amber-400", text: "text-amber-200" },
  "Appeal to Fear": { bg: "bg-purple-500/20", border: "border-purple-400", text: "text-purple-200" },
  "Appeal to Authority": { bg: "bg-emerald-500/20", border: "border-emerald-400", text: "text-emerald-200" },
  "Black-and-White Fallacy": { bg: "bg-cyan-500/20", border: "border-cyan-400", text: "text-cyan-200" },
  "Doubt": { bg: "bg-blue-500/20", border: "border-blue-400", text: "text-blue-200" },
};

export const Legend: React.FC = () => {
  return (
    <div className="flex flex-wrap items-center gap-2 mb-4 p-3 rounded-xl bg-slate-900/60 border border-slate-800 text-xs">
      <span className="font-semibold text-slate-400 mr-2">Techniques:</span>
      {Object.entries(TECHNIQUE_COLORS).map(([tech, colors]) => (
        <div key={tech} className={`px-2.5 py-1 rounded-lg border ${colors.bg} ${colors.border} ${colors.text} flex items-center space-x-1.5`}>
          <span className="w-1.5 h-1.5 rounded-full bg-current" />
          <span>{tech}</span>
        </div>
      ))}
    </div>
  );
};
