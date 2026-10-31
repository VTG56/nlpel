import React from 'react';

export const TECHNIQUE_COLOR_MAP: Record<string, { bg: string; border: string; text: string; badge: string }> = {
  "Appeal_to_Authority": { bg: "bg-emerald-500/25", border: "border-emerald-400", text: "text-emerald-200", badge: "bg-emerald-500/10 text-emerald-400 border-emerald-500/20" },
  "Appeal_to_fear-prejudice": { bg: "bg-purple-500/25", border: "border-purple-400", text: "text-purple-200", badge: "bg-purple-500/10 text-purple-400 border-purple-500/20" },
  "Appeal to Fear": { bg: "bg-purple-500/25", border: "border-purple-400", text: "text-purple-200", badge: "bg-purple-500/10 text-purple-400 border-purple-500/20" },
  "Bandwagon,Reductio_ad_hitlerum": { bg: "bg-pink-500/25", border: "border-pink-400", text: "text-pink-200", badge: "bg-pink-500/10 text-pink-400 border-pink-500/20" },
  "Black-and-White_Fallacy": { bg: "bg-cyan-500/25", border: "border-cyan-400", text: "text-cyan-200", badge: "bg-cyan-500/10 text-cyan-400 border-cyan-500/20" },
  "Causal_Oversimplification": { bg: "bg-blue-500/25", border: "border-blue-400", text: "text-blue-200", badge: "bg-blue-500/10 text-blue-400 border-blue-500/20" },
  "Doubt": { bg: "bg-sky-500/25", border: "border-sky-400", text: "text-sky-200", badge: "bg-sky-500/10 text-sky-400 border-sky-500/20" },
  "Exaggeration,Minimisation": { bg: "bg-amber-500/25", border: "border-amber-400", text: "text-amber-200", badge: "bg-amber-500/10 text-amber-400 border-amber-500/20" },
  "Flag-Waving": { bg: "bg-red-500/25", border: "border-red-400", text: "text-red-200", badge: "bg-red-500/10 text-red-400 border-red-500/20" },
  "Loaded_Language": { bg: "bg-indigo-500/25", border: "border-indigo-400", text: "text-indigo-200", badge: "bg-indigo-500/10 text-indigo-400 border-indigo-500/20" },
  "Loaded Language": { bg: "bg-indigo-500/25", border: "border-indigo-400", text: "text-indigo-200", badge: "bg-indigo-500/10 text-indigo-400 border-indigo-500/20" },
  "Name_Calling,Labeling": { bg: "bg-rose-500/25", border: "border-rose-400", text: "text-rose-200", badge: "bg-rose-500/10 text-rose-400 border-rose-500/20" },
  "Name Calling/Labeling": { bg: "bg-rose-500/25", border: "border-rose-400", text: "text-rose-200", badge: "bg-rose-500/10 text-rose-400 border-rose-500/20" },
  "Repetition": { bg: "bg-teal-500/25", border: "border-teal-400", text: "text-teal-200", badge: "bg-teal-500/10 text-teal-400 border-teal-500/20" },
  "Slogans": { bg: "bg-orange-500/25", border: "border-orange-400", text: "text-orange-200", badge: "bg-orange-500/10 text-orange-400 border-orange-500/20" },
  "Thought-terminating_Cliches": { bg: "bg-yellow-500/25", border: "border-yellow-400", text: "text-yellow-200", badge: "bg-yellow-500/10 text-yellow-400 border-yellow-500/20" },
  "Whataboutism,Straw_Men,Red_Herring": { bg: "bg-zinc-500/25", border: "border-zinc-400", text: "text-zinc-200", badge: "bg-zinc-500/10 text-zinc-400 border-zinc-500/20" },
};

export const DEFAULT_TECHNIQUE_COLOR = {
  bg: "bg-indigo-500/25",
  border: "border-indigo-400",
  text: "text-indigo-200",
  badge: "bg-indigo-500/10 text-indigo-400 border-indigo-500/20",
};

export function getTechniqueColors(technique: string) {
  return TECHNIQUE_COLOR_MAP[technique] || DEFAULT_TECHNIQUE_COLOR;
}

export const Legend: React.FC = () => {
  // Display primary/representative techniques in legend
  const displayTechniques = [
    "Loaded_Language",
    "Appeal_to_fear-prejudice",
    "Name_Calling,Labeling",
    "Exaggeration,Minimisation",
    "Appeal_to_Authority",
    "Black-and-White_Fallacy",
    "Doubt",
    "Causal_Oversimplification",
    "Repetition",
    "Slogans",
  ];

  return (
    <div className="flex flex-wrap items-center gap-2 mb-4 p-3 rounded-xl bg-slate-900/60 border border-slate-800 text-xs">
      <span className="font-semibold text-slate-400 mr-2">Techniques:</span>
      {displayTechniques.map((tech) => {
        const colors = getTechniqueColors(tech);
        const displayName = tech.replace(/[_,-]/g, " ");
        return (
          <div key={tech} className={`px-2.5 py-1 rounded-lg border ${colors.bg} ${colors.border} ${colors.text} flex items-center space-x-1.5`}>
            <span className="w-1.5 h-1.5 rounded-full bg-current" />
            <span>{displayName}</span>
          </div>
        );
      })}
    </div>
  );
};
