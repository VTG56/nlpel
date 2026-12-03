export interface TechniqueStyle {
  bg: string;
  border: string;
  text: string;
  badge: string;
  dotBg: string;
}

// All 14 SemEval techniques tuned for high-contrast editorial paper surfaces
export const TECHNIQUE_COLOR_MAP: Record<string, TechniqueStyle> = {
  "Appeal_to_Authority": {
    bg: "bg-emerald-50",
    border: "border-emerald-700",
    text: "text-[#18181B]",
    badge: "bg-emerald-50 text-emerald-900 border-emerald-300",
    dotBg: "bg-emerald-700",
  },
  "Appeal_to_fear-prejudice": {
    bg: "bg-purple-50",
    border: "border-purple-700",
    text: "text-[#18181B]",
    badge: "bg-purple-50 text-purple-900 border-purple-300",
    dotBg: "bg-purple-700",
  },
  "Bandwagon,Reductio_ad_hitlerum": {
    bg: "bg-pink-50",
    border: "border-pink-700",
    text: "text-[#18181B]",
    badge: "bg-pink-50 text-pink-900 border-pink-300",
    dotBg: "bg-pink-700",
  },
  "Black-and-White_Fallacy": {
    bg: "bg-cyan-50",
    border: "border-cyan-700",
    text: "text-[#18181B]",
    badge: "bg-cyan-50 text-cyan-900 border-cyan-300",
    dotBg: "bg-cyan-700",
  },
  "Causal_Oversimplification": {
    bg: "bg-sky-50",
    border: "border-sky-700",
    text: "text-[#18181B]",
    badge: "bg-sky-50 text-sky-900 border-sky-300",
    dotBg: "bg-sky-700",
  },
  "Doubt": {
    bg: "bg-indigo-50",
    border: "border-indigo-700",
    text: "text-[#18181B]",
    badge: "bg-indigo-50 text-indigo-900 border-indigo-300",
    dotBg: "bg-indigo-700",
  },
  "Exaggeration,Minimisation": {
    bg: "bg-amber-50",
    border: "border-amber-700",
    text: "text-[#18181B]",
    badge: "bg-amber-50 text-amber-900 border-amber-300",
    dotBg: "bg-amber-700",
  },
  "Flag-Waving": {
    bg: "bg-red-50",
    border: "border-red-700",
    text: "text-[#18181B]",
    badge: "bg-red-50 text-red-900 border-red-300",
    dotBg: "bg-red-700",
  },
  "Loaded_Language": {
    bg: "bg-slate-100",
    border: "border-[#1E3A5F]",
    text: "text-[#18181B]",
    badge: "bg-[#EEF3F8] text-[#1E3A5F] border-[#B8C7D9]",
    dotBg: "bg-[#1E3A5F]",
  },
  "Name_Calling,Labeling": {
    bg: "bg-rose-50",
    border: "border-rose-700",
    text: "text-[#18181B]",
    badge: "bg-rose-50 text-rose-900 border-rose-300",
    dotBg: "bg-rose-700",
  },
  "Repetition": {
    bg: "bg-teal-50",
    border: "border-teal-700",
    text: "text-[#18181B]",
    badge: "bg-teal-50 text-teal-900 border-teal-300",
    dotBg: "bg-teal-700",
  },
  "Slogans": {
    bg: "bg-orange-50",
    border: "border-orange-700",
    text: "text-[#18181B]",
    badge: "bg-orange-50 text-orange-900 border-orange-300",
    dotBg: "bg-orange-700",
  },
  "Thought-terminating_Cliches": {
    bg: "bg-yellow-50",
    border: "border-yellow-700",
    text: "text-[#18181B]",
    badge: "bg-yellow-50 text-yellow-900 border-yellow-300",
    dotBg: "bg-yellow-700",
  },
  "Whataboutism,Straw_Men,Red_Herring": {
    bg: "bg-violet-50",
    border: "border-violet-700",
    text: "text-[#18181B]",
    badge: "bg-violet-50 text-violet-900 border-violet-300",
    dotBg: "bg-violet-700",
  },
};

export const DEFAULT_TECHNIQUE_COLOR: TechniqueStyle = {
  bg: "bg-stone-100",
  border: "border-stone-600",
  text: "text-[#18181B]",
  badge: "bg-stone-100 text-stone-800 border-stone-300",
  dotBg: "bg-stone-600",
};

export function getTechniqueColors(technique: string): TechniqueStyle {
  if (!technique) return DEFAULT_TECHNIQUE_COLOR;
  if (TECHNIQUE_COLOR_MAP[technique]) {
    return TECHNIQUE_COLOR_MAP[technique];
  }
  const normalized = technique.trim();
  if (TECHNIQUE_COLOR_MAP[normalized]) {
    return TECHNIQUE_COLOR_MAP[normalized];
  }
  const underscoreKey = normalized.replace(/\s+/g, "_");
  if (TECHNIQUE_COLOR_MAP[underscoreKey]) {
    return TECHNIQUE_COLOR_MAP[underscoreKey];
  }
  const foundKey = Object.keys(TECHNIQUE_COLOR_MAP).find(
    (k) =>
      k.toLowerCase() === normalized.toLowerCase() ||
      k.replace(/[_,-]/g, " ").toLowerCase() ===
        normalized.replace(/[_,-]/g, " ").toLowerCase()
  );
  if (foundKey) {
    return TECHNIQUE_COLOR_MAP[foundKey];
  }

  return DEFAULT_TECHNIQUE_COLOR;
}

export const ALL_TECHNIQUES = Object.keys(TECHNIQUE_COLOR_MAP);
