import React, { useEffect, useState } from "react";
import {
  AlertTriangle,
  CheckCircle2,
  GitBranch,
  Info,
  Loader2,
  RefreshCw,
  Scale,
  ShieldAlert,
} from "lucide-react";
import { extractArguments } from "../services/api";
import { ArgumentGraphView } from "./ArgumentGraphView";
import {
  ArgumentComponent,
  ArgumentExtractResponse,
  ArgumentRole,
} from "../types";

interface ClaimEvidencePanelProps {
  originalText: string;
  initialData?: ArgumentExtractResponse | null;
  onDataLoaded?: (data: ArgumentExtractResponse) => void;
}

const ROLE_STYLES: Record<
  ArgumentRole,
  {
    label: string;
    badge: string;
    highlight: string;
    dot: string;
  }
> = {
  main_claim: {
    label: "Main Claim",
    badge: "bg-indigo-500/15 text-indigo-300 border-indigo-500/30",
    highlight: "bg-indigo-500/25 border-b-2 border-indigo-400 text-indigo-100",
    dot: "bg-indigo-400",
  },
  claim: {
    label: "Claim",
    badge: "bg-sky-500/15 text-sky-300 border-sky-500/30",
    highlight: "bg-sky-500/20 border-b-2 border-sky-400 text-sky-100",
    dot: "bg-sky-400",
  },
  evidence: {
    label: "Evidence",
    badge: "bg-emerald-500/15 text-emerald-300 border-emerald-500/30",
    highlight: "bg-emerald-500/20 border-b-2 border-emerald-400 text-emerald-100",
    dot: "bg-emerald-400",
  },
  supporting_statement: {
    label: "Supporting Statement",
    badge: "bg-teal-500/15 text-teal-300 border-teal-500/30",
    highlight: "bg-teal-500/20 border-b-2 border-teal-400 text-teal-100",
    dot: "bg-teal-400",
  },
  counterargument: {
    label: "Counterargument",
    badge: "bg-rose-500/15 text-rose-300 border-rose-500/30",
    highlight: "bg-rose-500/25 border-b-2 border-rose-400 text-rose-100",
    dot: "bg-rose-400",
  },
  unsupported_assertion: {
    label: "Unsupported Assertion",
    badge: "bg-amber-500/15 text-amber-300 border-amber-500/30",
    highlight: "bg-amber-500/25 border-b-2 border-amber-400 text-amber-100",
    dot: "bg-amber-400",
  },
};

export const ClaimEvidencePanel: React.FC<ClaimEvidencePanelProps> = ({
  originalText,
  initialData = null,
  onDataLoaded,
}) => {
  const [data, setData] = useState<ArgumentExtractResponse | null>(initialData);
  const [isLoading, setIsLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [selectedId, setSelectedId] = useState<string | null>(null);
  const [roleFilter, setRoleFilter] = useState<string>("all");

  const runExtraction = async () => {
    setIsLoading(true);
    setError(null);
    try {
      const res = await extractArguments(originalText);
      setData(res);
      setSelectedId(null);
      onDataLoaded?.(res);
    } catch (err: any) {
      setError(err.message || "Failed to extract claims and evidence.");
    } finally {
      setIsLoading(false);
    }
  };

  useEffect(() => {
    if (initialData && initialData.original_text === originalText) {
      setData(initialData);
      setSelectedId(null);
      setError(null);
      setIsLoading(false);
      return;
    }
    setData(null);
    setSelectedId(null);
    runExtraction();
  }, [originalText, initialData]);

  if (isLoading) {
    return (
      <div className="py-16 text-center space-y-3">
        <Loader2 className="w-7 h-7 animate-spin text-indigo-400 mx-auto" />
        <p className="text-sm text-slate-300 font-medium">
          Extracting claims, supporting evidence, and counterarguments...
        </p>
        <p className="text-xs text-slate-500">
          Running argument component & stance classification models
        </p>
      </div>
    );
  }

  if (error) {
    return (
      <div className="p-5 rounded-xl bg-rose-500/10 border border-rose-500/30 text-rose-300 text-xs space-y-3">
        <div className="flex items-start space-x-2.5">
          <ShieldAlert className="w-4 h-4 text-rose-400 flex-shrink-0 mt-0.5" />
          <div>
            <p className="font-semibold">Claim & Evidence Extraction Error</p>
            <p className="mt-1 text-rose-200/80">{error}</p>
          </div>
        </div>
        <button
          onClick={runExtraction}
          className="px-3 py-1.5 rounded-lg bg-slate-800 hover:bg-slate-700 text-slate-200 inline-flex items-center space-x-1.5 border border-slate-700"
        >
          <RefreshCw className="w-3.5 h-3.5" />
          <span>Retry Extraction</span>
        </button>
      </div>
    );
  }

  if (!data) return null;

  const componentMap = new Map<string, ArgumentComponent>(
    data.components.map((c) => [c.id, c])
  );

  const filteredComponents =
    roleFilter === "all"
      ? data.components
      : data.components.filter((c) => c.role === roleFilter);

  const renderHighlightedArticle = () => {
    const sorted = [...data.components].sort((a, b) => a.start - b.start);
    const nodes: React.ReactNode[] = [];
    let cursor = 0;

    sorted.forEach((comp) => {
      if (comp.start < cursor || comp.end > originalText.length || comp.start >= comp.end) {
        return;
      }
      if (comp.start > cursor) {
        nodes.push(
          <span key={`plain-${cursor}-${comp.start}`} className="text-slate-400">
            {originalText.slice(cursor, comp.start)}
          </span>
        );
      }

      const style = ROLE_STYLES[comp.role] ?? ROLE_STYLES.claim;
      const isSelected = selectedId === comp.id;

      nodes.push(
        <mark
          key={comp.id}
          onClick={() => setSelectedId(comp.id)}
          className={`${style.highlight} px-1 py-0.5 rounded cursor-pointer transition-all ${
            isSelected ? "ring-2 ring-white/70 shadow-md" : "hover:opacity-90"
          }`}
          title={`${style.label} (${Math.round(comp.confidence * 100)}%)`}
        >
          {originalText.slice(comp.start, comp.end)}
          <span className="ml-1.5 px-1.5 py-0.2 rounded bg-slate-950/90 text-[10px] font-sans uppercase tracking-wide border border-slate-700/80 text-slate-200">
            {style.label}
          </span>
        </mark>
      );

      cursor = comp.end;
    });

    if (cursor < originalText.length) {
      nodes.push(
        <span key={`plain-${cursor}-end`} className="text-slate-400">
          {originalText.slice(cursor)}
        </span>
      );
    }

    return <div className="whitespace-pre-wrap text-sm leading-relaxed">{nodes}</div>;
  };

  return (
    <div className="space-y-4">
      {/* Disclaimer */}
      <div className="p-3 rounded-xl bg-indigo-500/10 border border-indigo-500/20 text-xs text-indigo-200 flex items-start space-x-2.5">
        <Info className="w-4 h-4 text-indigo-400 flex-shrink-0 mt-0.5" />
        <div>
          <span className="font-medium">{data.disclaimer}</span>
          <span className="ml-2 text-[10px] font-mono text-indigo-300/80">
            ({data.model_version})
          </span>
        </div>
      </div>

      {/* Summary Badges */}
      <div className="flex flex-wrap gap-2 text-xs">
        <button
          onClick={() => setRoleFilter("all")}
          className={`px-2.5 py-1 rounded-lg border transition-colors ${
            roleFilter === "all"
              ? "bg-indigo-600 text-white border-indigo-500"
              : "bg-slate-900 text-slate-300 border-slate-800 hover:border-slate-700"
          }`}
        >
          All ({data.summary.total_components})
        </button>
        {(
          [
            ["main_claim", data.summary.main_claims],
            ["claim", data.summary.claims],
            ["evidence", data.summary.evidence],
            ["supporting_statement", data.summary.supporting_statements],
            ["counterargument", data.summary.counterarguments],
            ["unsupported_assertion", data.summary.unsupported_assertions],
          ] as [ArgumentRole, number][]
        ).map(([role, count]) => {
          const style = ROLE_STYLES[role];
          return (
            <button
              key={role}
              onClick={() => setRoleFilter(roleFilter === role ? "all" : role)}
              className={`px-2.5 py-1 rounded-lg border flex items-center space-x-1.5 transition-all ${
                roleFilter === role
                  ? "ring-1 ring-white/60 " + style.badge
                  : style.badge + " opacity-85 hover:opacity-100"
              }`}
            >
              <span className={`w-1.5 h-1.5 rounded-full ${style.dot}`} />
              <span>
                {style.label} ({count})
              </span>
            </button>
          );
        })}
      </div>

      {/* Interactive Argument Graph */}
      <ArgumentGraphView
        graph={data.graph}
        originalText={originalText}
        selectedId={selectedId}
        onSelectNode={(id) => setSelectedId(id)}
      />

      {/* Annotated Passage */}
      <div className="p-4 rounded-xl bg-slate-900/70 border border-slate-800 max-h-[260px] overflow-y-auto">
        {data.components.length > 0 ? (
          renderHighlightedArticle()
        ) : (
          <p className="text-xs text-slate-500">
            No structured claim or evidence spans were detected in this text.
          </p>
        )}
      </div>

      {/* Extracted Components & Relations */}
      <div className="space-y-2.5 max-h-[300px] overflow-y-auto pr-1">
        {filteredComponents.map((comp) => {
          const style = ROLE_STYLES[comp.role] ?? ROLE_STYLES.claim;
          const isSelected = selectedId === comp.id;
          const outgoing = data.relations.filter((r) => r.source_id === comp.id);
          const incoming = data.relations.filter((r) => r.target_id === comp.id);

          return (
            <div
              key={comp.id}
              onClick={() => setSelectedId(comp.id)}
              className={`p-3.5 rounded-xl border cursor-pointer transition-all text-left ${
                isSelected
                  ? "bg-slate-800/90 border-indigo-500 ring-1 ring-indigo-500"
                  : "bg-slate-900/50 border-slate-800 hover:border-slate-700"
              }`}
            >
              <div className="flex items-center justify-between gap-2">
                <div className="flex items-center space-x-2">
                  <span
                    className={`text-[11px] font-semibold px-2 py-0.5 rounded-md border flex items-center space-x-1.5 ${style.badge}`}
                  >
                    <span className={`w-1.5 h-1.5 rounded-full ${style.dot}`} />
                    <span>{style.label}</span>
                  </span>
                  <span className="text-[10px] font-mono text-slate-500">
                    {comp.id} [{comp.start}:{comp.end}]
                  </span>
                </div>
                <span className="text-[11px] text-slate-400">
                  Conf:{" "}
                  <span className="font-semibold text-slate-200">
                    {Math.round(comp.confidence * 100)}%
                  </span>
                </span>
              </div>

              <p className="mt-2 text-xs text-slate-200 leading-relaxed">
                "{comp.text}"
              </p>

              {comp.evidence_note && (
                <div className="mt-2 flex items-center space-x-1.5 text-[11px] text-slate-400">
                  {comp.is_supported === false ? (
                    <AlertTriangle className="w-3.5 h-3.5 text-amber-400 flex-shrink-0" />
                  ) : comp.has_concrete_evidence ? (
                    <CheckCircle2 className="w-3.5 h-3.5 text-emerald-400 flex-shrink-0" />
                  ) : (
                    <Scale className="w-3.5 h-3.5 text-slate-400 flex-shrink-0" />
                  )}
                  <span>{comp.evidence_note}</span>
                </div>
              )}

              {(outgoing.length > 0 || incoming.length > 0) && (
                <div className="mt-2.5 pt-2 border-t border-slate-800/80 space-y-1 text-[11px]">
                  {outgoing.map((rel, i) => {
                    const target = componentMap.get(rel.target_id);
                    return (
                      <div
                        key={`out-${i}`}
                        className="flex items-start space-x-1.5 text-slate-300"
                      >
                        <GitBranch className="w-3.5 h-3.5 text-indigo-400 mt-0.5 flex-shrink-0" />
                        <span>
                          <span className="font-semibold uppercase text-indigo-300">
                            {rel.relation}
                          </span>{" "}
                          <span className="font-mono text-slate-400">
                            {rel.target_id}
                          </span>
                          {target ? `: "${target.text.slice(0, 80)}${target.text.length > 80 ? "..." : ""}"` : ""}
                        </span>
                      </div>
                    );
                  })}
                  {incoming.map((rel, i) => {
                    const src = componentMap.get(rel.source_id);
                    return (
                      <div
                        key={`in-${i}`}
                        className="flex items-start space-x-1.5 text-slate-400"
                      >
                        <GitBranch className="w-3.5 h-3.5 text-emerald-400 mt-0.5 flex-shrink-0" />
                        <span>
                          <span className="font-mono text-slate-300">
                            {rel.source_id}
                          </span>{" "}
                          <span className="font-semibold text-emerald-300">
                            {rel.relation}
                          </span>{" "}
                          this
                          {src ? `: "${src.text.slice(0, 70)}${src.text.length > 70 ? "..." : ""}"` : ""}
                        </span>
                      </div>
                    );
                  })}
                </div>
              )}
            </div>
          );
        })}
      </div>
    </div>
  );
};
