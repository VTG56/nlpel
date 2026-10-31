export interface TechniqueStyle {
  bg: string;
  border: string;
  text: string;
  badge: string;
  dotBg: string;
}

// All 14 techniques from label_map.json
export const TECHNIQUE_COLOR_MAP: Record<string, TechniqueStyle> = {
  "Appeal_to_Authority": {
    bg: "bg-emerald-500/25",
    border: "border-emerald-400",
    text: "text-emerald-200",
    badge: "bg-emerald-500/10 text-emerald-400 border-emerald-500/20",
    dotBg: "bg-emerald-400",
  },
  "Appeal_to_fear-prejudice": {
    bg: "bg-purple-500/25",
    border: "border-purple-400",
    text: "text-purple-200",
    badge: "bg-purple-500/10 text-purple-400 border-purple-500/20",
    dotBg: "bg-purple-400",
  },
  "Bandwagon,Reductio_ad_hitlerum": {
    bg: "bg-pink-500/25",
    border: "border-pink-400",
    text: "text-pink-200",
    badge: "bg-pink-500/10 text-pink-400 border-pink-500/20",
    dotBg: "bg-pink-400",
  },
  "Black-and-White_Fallacy": {
    bg: "bg-cyan-500/25",
    border: "border-cyan-400",
    text: "text-cyan-200",
    badge: "bg-cyan-500/10 text-cyan-400 border-cyan-500/20",
    dotBg: "bg-cyan-400",
  },
  "Causal_Oversimplification": {
    bg: "bg-blue-500/25",
    border: "border-blue-400",
    text: "text-blue-200",
    badge: "bg-blue-500/10 text-blue-400 border-blue-500/20",
    dotBg: "bg-blue-400",
  },
  "Doubt": {
    bg: "bg-sky-500/25",
    border: "border-sky-400",
    text: "text-sky-200",
    badge: "bg-sky-500/10 text-sky-400 border-sky-500/20",
    dotBg: "bg-sky-400",
  },
  "Exaggeration,Minimisation": {
    bg: "bg-amber-500/25",
    border: "border-amber-400",
    text: "text-amber-200",
    badge: "bg-amber-500/10 text-amber-400 border-amber-500/20",
    dotBg: "bg-amber-400",
  },
  "Flag-Waving": {
    bg: "bg-red-500/25",
    border: "border-red-400",
    text: "text-red-200",
    badge: "bg-red-500/10 text-red-400 border-red-500/20",
    dotBg: "bg-red-400",
  },
  "Loaded_Language": {
    bg: "bg-indigo-500/25",
    border: "border-indigo-400",
    text: "text-indigo-200",
    badge: "bg-indigo-500/10 text-indigo-400 border-indigo-500/20",
    dotBg: "bg-indigo-400",
  },
  "Name_Calling,Labeling": {
    bg: "bg-rose-500/25",
    border: "border-rose-400",
    text: "text-rose-200",
    badge: "bg-rose-500/10 text-rose-400 border-rose-500/20",
    dotBg: "bg-rose-400",
  },
  "Repetition": {
    bg: "bg-teal-500/25",
    border: "border-teal-400",
    text: "text-teal-200",
    badge: "bg-teal-500/10 text-teal-400 border-teal-500/20",
    dotBg: "bg-teal-400",
  },
  "Slogans": {
    bg: "bg-orange-500/25",
    border: "border-orange-400",
    text: "text-orange-200",
    badge: "bg-orange-500/10 text-orange-400 border-orange-500/20",
    dotBg: "bg-orange-400",
  },
  "Thought-terminating_Cliches": {
    bg: "bg-yellow-500/25",
    border: "border-yellow-400",
    text: "text-yellow-200",
    badge: "bg-yellow-500/10 text-yellow-400 border-yellow-500/20",
    dotBg: "bg-yellow-400",
  },
  "Whataboutism,Straw_Men,Red_Herring": {
    bg: "bg-violet-500/25",
    border: "border-violet-400",
    text: "text-violet-200",
    badge: "bg-violet-500/10 text-violet-400 border-violet-500/20",
    dotBg: "bg-violet-400",
  },
};

export const DEFAULT_TECHNIQUE_COLOR: TechniqueStyle = {
  bg: "bg-slate-500/25",
  border: "border-slate-400",
  text: "text-slate-200",
  badge: "bg-slate-500/10 text-slate-400 border-slate-500/20",
  dotBg: "bg-slate-400",
};

export function getTechniqueColors(technique: string): TechniqueStyle {
  if (!technique) return DEFAULT_TECHNIQUE_COLOR;
  if (TECHNIQUE_COLOR_MAP[technique]) {
    return TECHNIQUE_COLOR_MAP[technique];
  }
  // Fallback normalization (e.g. spaces vs underscores or common variations)
  const normalized = technique.trim();
  if (TECHNIQUE_COLOR_MAP[normalized]) {
    return TECHNIQUE_COLOR_MAP[normalized];
  }
  const underscoreKey = normalized.replace(/\s+/g, '_');
  if (TECHNIQUE_COLOR_MAP[underscoreKey]) {
    return TECHNIQUE_COLOR_MAP[underscoreKey];
  }
  // Try case-insensitive or partial matching
  const foundKey = Object.keys(TECHNIQUE_COLOR_MAP).find(
    (k) => k.toLowerCase() === normalized.toLowerCase() || k.replace(/[_,-]/g, " ").toLowerCase() === normalized.replace(/[_,-]/g, " ").toLowerCase()
  );
  if (foundKey) {
    return TECHNIQUE_COLOR_MAP[foundKey];
  }

  return DEFAULT_TECHNIQUE_COLOR;
}

export const ALL_TECHNIQUES = Object.keys(TECHNIQUE_COLOR_MAP);
