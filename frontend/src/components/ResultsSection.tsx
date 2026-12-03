import React, { useMemo, useState } from "react";
import { ArrowLeft, Bookmark, Check, Loader2 } from "lucide-react";
import {
  AnalyzeResponse,
  ArgumentExtractResponse,
  FallacyDetectResponse,
  RewriteResponse,
} from "../types";
import { OriginalTextViewer } from "./OriginalTextViewer";
import { TechniqueList } from "./TechniqueList";
import { NeutralRewritePanel } from "./NeutralRewritePanel";
import { ClaimEvidencePanel } from "./ClaimEvidencePanel";
import { LogicalFallacyPanel } from "./LogicalFallacyPanel";
import { Legend } from "./Legend";

interface ResultsSectionProps {
  analysis: AnalyzeResponse;
  onReset: () => void;
  initialRewrite?: RewriteResponse | null;
  initialArguments?: ArgumentExtractResponse | null;
  initialFallacies?: FallacyDetectResponse | null;
  onRewriteLoaded?: (rewrite: RewriteResponse) => void;
  onArgumentsLoaded?: (data: ArgumentExtractResponse) => void;
  onFallaciesLoaded?: (data: FallacyDetectResponse) => void;
  onSaveAnalysis?: () => void;
  isSaving?: boolean;
  savedRecordId?: string | null;
  saveError?: string | null;
}

type ResultTab = "highlights" | "arguments" | "fallacies" | "rewrite";

export const ResultsSection: React.FC<ResultsSectionProps> = ({
  analysis,
  onReset,
  initialRewrite = null,
  initialArguments = null,
  initialFallacies = null,
  onRewriteLoaded,
  onArgumentsLoaded,
  onFallaciesLoaded,
  onSaveAnalysis,
  isSaving = false,
  savedRecordId = null,
  saveError = null,
}) => {
  const [selectedSpanIndex, setSelectedSpanIndex] = useState<number | null>(
    analysis.detections.length > 0 ? 0 : null
  );
  const [jumpRequestToken, setJumpRequestToken] = useState(0);
  const [activeTab, setActiveTab] = useState<ResultTab>("highlights");

  const activeTechniques = useMemo(
    () => Array.from(new Set(analysis.detections.map((d) => d.technique).filter(Boolean))),
    [analysis.detections]
  );

  const handleSelectFromArticle = (idx: number) => {
    setSelectedSpanIndex(idx);
  };

  const handleJumpToText = (idx: number) => {
    setSelectedSpanIndex(idx);
    setJumpRequestToken((n) => n + 1);
  };

  const tabs: { id: ResultTab; label: string }[] = [
    { id: "highlights", label: "Highlights" },
    { id: "arguments", label: "Arguments" },
    { id: "fallacies", label: "Fallacies" },
    { id: "rewrite", label: "Neutral Rewrite" },
  ];

  return (
    <div className="space-y-5">
      {/* Compact Workspace Toolbar */}
      <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-3 pb-4 border-b border-[#E4DFD5]">
        <div className="flex flex-wrap items-center gap-3">
          <button
            type="button"
            onClick={onReset}
            className="px-3 py-1.5 rounded-md border border-[#D6CFC2] bg-white hover:bg-[#F3EFE7] text-[#18181B] text-xs font-medium inline-flex items-center space-x-1.5 cursor-pointer"
          >
            <ArrowLeft className="w-3.5 h-3.5 text-[#1E3A5F]" />
            <span>New Analysis</span>
          </button>

          <div className="flex flex-wrap items-center gap-2 text-xs text-[#57534E]">
            <span>
              <strong className="text-[#18181B]">{analysis.detections.length}</strong>{" "}
              {analysis.detections.length === 1 ? "span" : "spans"}
            </span>
            <span aria-hidden="true">·</span>
            <span className="font-mono text-[11px]">{analysis.model_version}</span>
            {analysis.explanation_provider && (
              <>
                <span aria-hidden="true">·</span>
                <span
                  className="font-mono text-[11px]"
                  data-testid="analysis-explanation-provider"
                >
                  Explanations: {analysis.explanation_provider}
                </span>
              </>
            )}
          </div>
        </div>

        {onSaveAnalysis && (
          <button
            type="button"
            onClick={onSaveAnalysis}
            disabled={isSaving}
            className={`px-3.5 py-1.5 rounded-md text-xs font-medium inline-flex items-center space-x-1.5 border cursor-pointer disabled:opacity-50 ${
              savedRecordId
                ? "bg-emerald-50 border-emerald-300 text-emerald-900 hover:bg-emerald-100"
                : "bg-[#1E3A5F] hover:bg-[#162C49] border-[#1E3A5F] text-white"
            }`}
          >
            {isSaving ? (
              <Loader2 className="w-3.5 h-3.5 animate-spin" />
            ) : savedRecordId ? (
              <Check className="w-3.5 h-3.5" />
            ) : (
              <Bookmark className="w-3.5 h-3.5" />
            )}
            <span>
              {isSaving
                ? "Saving..."
                : savedRecordId
                ? "Saved to History"
                : "Save Analysis"}
            </span>
          </button>
        )}
      </div>

      {saveError && (
        <div
          role="alert"
          className="p-3 rounded-md bg-amber-50 border border-amber-300 text-amber-950 text-xs"
        >
          Could not save analysis to history: {saveError}
        </div>
      )}

      {/* Compact Section Tabs */}
      <nav
        aria-label="Analysis Views"
        role="tablist"
        className="flex flex-wrap border-b border-[#E4DFD5] gap-1"
      >
        {tabs.map((tab) => {
          const isActive = activeTab === tab.id;
          return (
            <button
              key={tab.id}
              type="button"
              role="tab"
              aria-selected={isActive}
              onClick={() => setActiveTab(tab.id)}
              className={`px-4 py-2.5 text-sm font-medium border-b-2 -mb-px transition-colors cursor-pointer ${
                isActive
                  ? "border-[#1E3A5F] text-[#1E3A5F]"
                  : "border-transparent text-[#57534E] hover:text-[#18181B] hover:border-[#D6CFC2]"
              }`}
            >
              {tab.label}
            </button>
          );
        })}
      </nav>

      {/* Active Tab Content */}
      {activeTab === "highlights" && (
        <div className="grid grid-cols-1 lg:grid-cols-12 gap-6 items-start">
          {/* Primary Reading Surface */}
          <div className="lg:col-span-8 bg-white border border-[#E4DFD5] rounded-lg p-5 sm:p-7">
            <Legend activeTechniques={activeTechniques} />
            <div className="max-h-[680px] overflow-y-auto pr-1">
              <OriginalTextViewer
                text={analysis.original_text}
                detections={analysis.detections}
                selectedSpanIndex={selectedSpanIndex}
                jumpRequestToken={jumpRequestToken}
                onSelectSpan={handleSelectFromArticle}
              />
            </div>
          </div>

          {/* Single Contextual Inspector (beside on desktop, below on narrow) */}
          <aside
            aria-label="Contextual Span Inspector"
            className="lg:col-span-4 bg-white border border-[#E4DFD5] rounded-lg p-5"
          >
            <h3 className="text-xs font-semibold uppercase tracking-wide text-[#57534E] mb-3">
              Contextual Inspector
            </h3>
            <TechniqueList
              detections={analysis.detections}
              selectedSpanIndex={selectedSpanIndex}
              onSelectSpan={handleSelectFromArticle}
              onJumpToText={handleJumpToText}
            />
          </aside>
        </div>
      )}

      {activeTab === "arguments" && (
        <div className="bg-white border border-[#E4DFD5] rounded-lg p-5 sm:p-6">
          <ClaimEvidencePanel
            originalText={analysis.original_text}
            initialData={initialArguments}
            onDataLoaded={onArgumentsLoaded}
          />
        </div>
      )}

      {activeTab === "fallacies" && (
        <div className="bg-white border border-[#E4DFD5] rounded-lg p-5 sm:p-6">
          <LogicalFallacyPanel
            originalText={analysis.original_text}
            initialData={initialFallacies}
            onDataLoaded={onFallaciesLoaded}
          />
        </div>
      )}

      {activeTab === "rewrite" && (
        <div className="bg-white border border-[#E4DFD5] rounded-lg p-5 sm:p-6">
          <NeutralRewritePanel
            originalText={analysis.original_text}
            detections={analysis.detections}
            initialRewrite={initialRewrite}
            onRewriteLoaded={onRewriteLoaded}
          />
        </div>
      )}
    </div>
  );
};
