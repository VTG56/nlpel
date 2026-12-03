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
    badge: "bg-[#EEF3F8] text-[#1E3A5F] border-[#C8D5E3]",
    highlight: "bg-[#EEF3F8] border-b-2 border-[#1E3A5F] text-[#18181B]",
    dot: "bg-[#1E3A5F]",
  },
  claim: {
    label: "Claim",
    badge: "bg-sky-50 text-sky-900 border-sky-300",
    highlight: "bg-sky-50 border-b-2 border-sky-700 text-[#18181B]",
    dot: "bg-sky-700",
  },
  evidence: {
    label: "Evidence",
    badge: "bg-emerald-50 text-emerald-900 border-emerald-300",
    highlight: "bg-emerald-50 border-b-2 border-emerald-700 text-[#18181B]",
    dot: "bg-emerald-700",
  },
  supporting_statement: {
    label: "Supporting Statement",
    badge: "bg-teal-50 text-teal-900 border-teal-300",
    highlight: "bg-teal-50 border-b-2 border-teal-700 text-[#18181B]",
    dot: "bg-teal-700",
  },
  counterargument: {
    label: "Counterargument",
    badge: "bg-rose-50 text-rose-900 border-rose-300",
    highlight: "bg-rose-50 border-b-2 border-rose-700 text-[#18181B]",
    dot: "bg-rose-700",
  },
  unsupported_assertion: {
    label: "Unsupported Assertion",
    badge: "bg-amber-50 text-amber-900 border-amber-300",
    highlight: "bg-amber-50 border-b-2 border-amber-700 text-[#18181B]",
    dot: "bg-amber-700",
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
        <Loader2 className="w-6 h-6 animate-spin text-[#1E3A5F] mx-auto" />
        <p className="text-sm text-[#18181B] font-medium">
          Extracting claims, supporting evidence, and counterarguments...
        </p>
        <p className="text-xs text-[#57534E]">
          Running ELECTRA argument &amp; stance inference
        </p>
      </div>
    );
  }

  if (error) {
    return (
      <div
        role="alert"
        className="p-4 rounded-md bg-rose-50 border border-rose-300 text-rose-950 text-xs space-y-3"
      >
        <div className="flex items-start space-x-2.5">
          <ShieldAlert className="w-4 h-4 text-rose-700 flex-shrink-0 mt-0.5" />
          <div>
            <p className="font-semibold">Claim &amp; Evidence Extraction Error</p>
            <p className="mt-1 text-rose-900">{error}</p>
          </div>
        </div>
        <button
          type="button"
          onClick={runExtraction}
          className="px-3 py-1.5 rounded border border-[#D6CFC2] bg-white hover:bg-[#FAF8F4] text-[#18181B] inline-flex items-center space-x-1.5 cursor-pointer"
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
          <span key={`plain-${cursor}-${comp.start}`} className="text-[#18181B]">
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
          className={`${style.highlight} px-1 py-0.5 rounded-sm cursor-pointer ${
            isSelected ? "ring-2 ring-[#1E3A5F]" : "hover:brightness-95"
          }`}
          title={`${style.label} (${Math.round(comp.confidence * 100)}%)`}
        >
          {originalText.slice(comp.start, comp.end)}
          <span className="ml-1.5 px-1.5 py-0.5 rounded bg-white text-[10px] font-sans uppercase tracking-wide border border-[#D6CFC2] text-[#18181B] font-semibold">
            {style.label}
          </span>
        </mark>
      );

      cursor = comp.end;
    });

    if (cursor < originalText.length) {
      nodes.push(
        <span key={`plain-${cursor}-end`} className="text-[#18181B]">
          {originalText.slice(cursor)}
        </span>
      );
    }

    return (
      <div className="whitespace-pre-wrap font-serif text-[16px] leading-[1.8]">
        {nodes}
      </div>
    );
  };

  return (
    <div className="space-y-5">
      {/* Disclaimer */}
      <div className="p-3 rounded-md bg-[#EEF3F8] border border-[#C8D5E3] text-xs text-[#1E3A5F] flex items-start space-x-2.5">
        <Info className="w-4 h-4 text-[#1E3A5F] flex-shrink-0 mt-0.5" />
        <div>
          <span className="font-medium">{data.disclaimer}</span>
          <span className="ml-2 text-[11px] font-mono text-[#57534E]">
            ({data.model_version})
          </span>
        </div>
      </div>

      {/* Role Filters */}
      <div className="flex flex-wrap gap-2 text-xs">
        <button
          type="button"
          onClick={() => setRoleFilter("all")}
          className={`px-2.5 py-1 rounded border cursor-pointer ${
            roleFilter === "all"
              ? "bg-[#1E3A5F] text-white border-[#1E3A5F]"
              : "bg-white text-[#18181B] border-[#D6CFC2] hover:bg-[#FAF8F4]"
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
              type="button"
              onClick={() => setRoleFilter(roleFilter === role ? "all" : role)}
              className={`px-2.5 py-1 rounded border inline-flex items-center space-x-1.5 cursor-pointer ${
                roleFilter === role
                  ? "ring-2 ring-[#1E3A5F] " + style.badge
                  : style.badge + " hover:brightness-95"
              }`}
            >
              <span className={`w-1.5 h-1.5 rounded-sm ${style.dot}`} />
              <span>
                {style.label} ({count})
              </span>
            </button>
          );
        })}
      </div>

      {/* Full-Width Interactive Argument Graph */}
      <ArgumentGraphView
        graph={data.graph}
        originalText={originalText}
        selectedId={selectedId}
        onSelectNode={(id) => setSelectedId(id)}
      />

      {/* Annotated Passage & Component List Side-by-Side on Desktop */}
      <div className="grid grid-cols-1 lg:grid-cols-12 gap-5">
        <div className="lg:col-span-6 p-5 rounded-md bg-white border border-[#E4DFD5] max-h-[460px] overflow-y-auto">
          <h4 className="text-xs font-semibold uppercase tracking-wide text-[#57534E] mb-3 pb-2 border-b border-[#EAE5DC]">
            Annotated Passage
          </h4>
          {data.components.length > 0 ? (
            renderHighlightedArticle()
          ) : (
            <p className="text-xs text-[#57534E]">
              No structured claim or evidence spans were detected in this text.
            </p>
          )}
        </div>

        <div className="lg:col-span-6 space-y-2.5 max-h-[460px] overflow-y-auto pr-1">
          {filteredComponents.map((comp) => {
            const style = ROLE_STYLES[comp.role] ?? ROLE_STYLES.claim;
            const isSelected = selectedId === comp.id;
            const outgoing = data.relations.filter((r) => r.source_id === comp.id);
            const incoming = data.relations.filter((r) => r.target_id === comp.id);

            return (
              <div
                key={comp.id}
                onClick={() => setSelectedId(comp.id)}
                className={`p-3.5 rounded-md border cursor-pointer text-left ${
                  isSelected
                    ? "bg-[#FAF8F4] border-[#1E3A5F] ring-1 ring-[#1E3A5F]"
                    : "bg-white border-[#E4DFD5] hover:border-[#C8C0B2]"
                }`}
              >
                <div className="flex items-center justify-between gap-2">
                  <div className="flex items-center space-x-2">
                    <span
                      className={`text-[11px] font-semibold px-2 py-0.5 rounded border inline-flex items-center space-x-1.5 ${style.badge}`}
                    >
                      <span className={`w-1.5 h-1.5 rounded-sm ${style.dot}`} />
                      <span>{style.label}</span>
                    </span>
                    <span className="text-[11px] font-mono text-[#57534E]">
                      {comp.id} [{comp.start}:{comp.end}]
                    </span>
                  </div>
                  <span className="text-[11px] text-[#57534E]">
                    Conf:{" "}
                    <span className="font-semibold text-[#18181B]">
                      {Math.round(comp.confidence * 100)}%
                    </span>
                  </span>
                </div>

                <p className="mt-2 font-serif text-sm text-[#18181B] leading-relaxed">
                  "{comp.text}"
                </p>

                {comp.evidence_note && (
                  <div className="mt-2 flex items-center space-x-1.5 text-[11px] text-[#57534E]">
                    {comp.is_supported === false ? (
                      <AlertTriangle className="w-3.5 h-3.5 text-amber-700 flex-shrink-0" />
                    ) : comp.has_concrete_evidence ? (
                      <CheckCircle2 className="w-3.5 h-3.5 text-emerald-700 flex-shrink-0" />
                    ) : (
                      <Scale className="w-3.5 h-3.5 text-[#57534E] flex-shrink-0" />
                    )}
                    <span>{comp.evidence_note}</span>
                  </div>
                )}

                {(outgoing.length > 0 || incoming.length > 0) && (
                  <div className="mt-2.5 pt-2 border-t border-[#EAE5DC] space-y-1 text-[11px]">
                    {outgoing.map((rel, i) => {
                      const target = componentMap.get(rel.target_id);
                      return (
                        <div
                          key={`out-${i}`}
                          className="flex items-start space-x-1.5 text-[#27272A]"
                        >
                          <GitBranch className="w-3.5 h-3.5 text-[#1E3A5F] mt-0.5 flex-shrink-0" />
                          <span>
                            <span className="font-semibold uppercase text-[#1E3A5F]">
                              {rel.relation}
                            </span>{" "}
                            <span className="font-mono text-[#57534E]">
                              {rel.target_id}
                            </span>
                            {target
                              ? `: "${target.text.slice(0, 80)}${
                                  target.text.length > 80 ? "..." : ""
                                }"`
                              : ""}
                          </span>
                        </div>
                      );
                    })}
                    {incoming.map((rel, i) => {
                      const src = componentMap.get(rel.source_id);
                      return (
                        <div
                          key={`in-${i}`}
                          className="flex items-start space-x-1.5 text-[#57534E]"
                        >
                          <GitBranch className="w-3.5 h-3.5 text-emerald-700 mt-0.5 flex-shrink-0" />
                          <span>
                            <span className="font-mono text-[#18181B]">
                              {rel.source_id}
                            </span>{" "}
                            <span className="font-semibold text-emerald-800">
                              {rel.relation}
                            </span>{" "}
                            this
                            {src
                              ? `: "${src.text.slice(0, 70)}${
                                  src.text.length > 70 ? "..." : ""
                                }"`
                              : ""}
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
    </div>
  );
};
