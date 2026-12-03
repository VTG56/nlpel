import React from "react";
import {
  AlertCircle,
  BookmarkCheck,
  Clock,
  FolderOpen,
  History,
  Loader2,
  RefreshCw,
  Trash2,
} from "lucide-react";
import { HistorySummaryItem } from "../types";

interface HistoryPanelProps {
  items: HistorySummaryItem[];
  storageMode: string | null;
  isLoading: boolean;
  error: string | null;
  reopeningId: string | null;
  deletingId: string | null;
  onRefresh: () => void;
  onReopen: (id: string) => void;
  onDelete: (id: string) => void;
}

export const HistoryPanel: React.FC<HistoryPanelProps> = ({
  items,
  storageMode,
  isLoading,
  error,
  reopeningId,
  deletingId,
  onRefresh,
  onReopen,
  onDelete,
}) => {
  const formatTimestamp = (iso: string) => {
    try {
      return new Date(iso).toLocaleString();
    } catch {
      return iso;
    }
  };

  return (
    <section
      className="mt-6 bg-white border border-[#E4DFD5] rounded-lg p-5 sm:p-6 space-y-4"
      data-testid="history-panel"
    >
      <div className="flex flex-wrap items-center justify-between gap-3 pb-3 border-b border-[#EAE5DC]">
        <div className="flex items-center space-x-2.5">
          <History className="w-4 h-4 text-[#1E3A5F]" />
          <div>
            <div className="flex flex-wrap items-center gap-2">
              <h2 className="text-sm font-semibold text-[#18181B]">
                Saved Analysis History ({items.length})
              </h2>
              {storageMode && (
                <span className="text-[11px] px-2 py-0.5 rounded border border-emerald-300 bg-emerald-50 text-emerald-900 font-mono">
                  {storageMode}
                </span>
              )}
            </div>
            <p className="text-xs text-[#57534E]">
              Session records saved when you click Save Analysis. Reopening restores saved outputs directly.
            </p>
          </div>
        </div>

        <button
          type="button"
          onClick={onRefresh}
          disabled={isLoading}
          className="px-3 py-1.5 rounded-md border border-[#D6CFC2] bg-[#FAF8F4] hover:bg-[#F3EFE7] disabled:opacity-50 text-[#18181B] text-xs font-medium inline-flex items-center space-x-1.5 cursor-pointer"
        >
          <RefreshCw className={`w-3.5 h-3.5 ${isLoading ? "animate-spin" : ""}`} />
          <span>Refresh</span>
        </button>
      </div>

      {error && (
        <div
          role="alert"
          className="p-3.5 rounded-md border border-amber-300 bg-amber-50 text-amber-950 text-xs flex items-start space-x-2.5"
        >
          <AlertCircle className="w-4 h-4 text-amber-700 flex-shrink-0 mt-0.5" />
          <div>
            <p className="font-semibold">Analysis History Unavailable</p>
            <p className="text-amber-900 mt-0.5">
              {error} — You can continue using propaganda analysis, rewriting, argument graphs, and fallacy detection.
            </p>
          </div>
        </div>
      )}

      {isLoading && items.length === 0 ? (
        <div className="py-8 text-center space-y-2 text-[#57534E] text-xs">
          <Loader2 className="w-5 h-5 animate-spin text-[#1E3A5F] mx-auto" />
          <p>Loading saved session history...</p>
        </div>
      ) : items.length === 0 ? (
        <div className="py-6 text-center rounded-md bg-[#FAF8F4] border border-[#EAE5DC] text-xs text-[#57534E] space-y-1">
          <BookmarkCheck className="w-4 h-4 text-[#8C857B] mx-auto" />
          <p className="font-medium text-[#18181B]">No saved analyses in this session yet</p>
        </div>
      ) : (
        <div className="divide-y divide-[#EAE5DC] border border-[#EAE5DC] rounded-md">
          {items.map((item) => {
            const isReopening = reopeningId === item.id;
            const isDeleting = deletingId === item.id;

            return (
              <div
                key={item.id}
                data-history-id={item.id}
                className="p-4 bg-white hover:bg-[#FAF8F4] transition-colors flex flex-col sm:flex-row sm:items-center justify-between gap-4"
              >
                <div className="space-y-1.5 min-w-0 flex-1">
                  <div className="flex flex-wrap items-center gap-2">
                    <h3 className="font-serif text-base font-semibold text-[#18181B] truncate max-w-lg">
                      {item.title}
                    </h3>
                    <span className="text-[11px] px-2 py-0.5 rounded border border-[#D6CFC2] bg-[#F3EFE7] text-[#18181B]">
                      {item.input_type === "file" && item.filename ? item.filename : item.input_type}
                    </span>
                    <span className="text-[11px] px-2 py-0.5 rounded border border-amber-300 bg-amber-50 text-amber-900">
                      {item.span_count} spans
                    </span>
                    {item.has_rewrite && (
                      <span className="text-[11px] px-2 py-0.5 rounded border border-[#C8D5E3] bg-[#EEF3F8] text-[#1E3A5F]">
                        Rewrite
                      </span>
                    )}
                    {item.has_arguments && (
                      <span className="text-[11px] px-2 py-0.5 rounded border border-sky-300 bg-sky-50 text-sky-900">
                        Claims &amp; Graph
                      </span>
                    )}
                    {item.has_fallacies && (
                      <span className="text-[11px] px-2 py-0.5 rounded border border-violet-300 bg-violet-50 text-violet-900">
                        Fallacies
                      </span>
                    )}
                  </div>

                  <p className="font-serif text-xs text-[#57534E] line-clamp-2">
                    {item.preview_text}
                  </p>

                  <div className="flex flex-wrap items-center gap-3 text-[11px] text-[#78716C]">
                    <span className="inline-flex items-center space-x-1">
                      <Clock className="w-3 h-3" />
                      <span>{formatTimestamp(item.created_at)}</span>
                    </span>
                    <span className="font-mono text-[10px]">{item.model_version}</span>
                  </div>
                </div>

                <div className="flex items-center space-x-2 flex-shrink-0">
                  <button
                    type="button"
                    onClick={() => onReopen(item.id)}
                    disabled={isReopening || isDeleting}
                    className="px-3 py-1.5 rounded-md bg-[#1E3A5F] hover:bg-[#162C49] disabled:opacity-50 text-white text-xs font-medium inline-flex items-center space-x-1.5 cursor-pointer"
                  >
                    {isReopening ? (
                      <Loader2 className="w-3.5 h-3.5 animate-spin" />
                    ) : (
                      <FolderOpen className="w-3.5 h-3.5" />
                    )}
                    <span>{isReopening ? "Opening..." : "Reopen"}</span>
                  </button>

                  <button
                    type="button"
                    onClick={() => onDelete(item.id)}
                    disabled={isReopening || isDeleting}
                    className="px-3 py-1.5 rounded-md border border-[#D6CFC2] bg-white hover:bg-rose-50 hover:border-rose-300 hover:text-rose-800 disabled:opacity-50 text-[#57534E] text-xs font-medium inline-flex items-center space-x-1.5 cursor-pointer"
                  >
                    {isDeleting ? (
                      <Loader2 className="w-3.5 h-3.5 animate-spin" />
                    ) : (
                      <Trash2 className="w-3.5 h-3.5" />
                    )}
                    <span>{isDeleting ? "Deleting..." : "Delete"}</span>
                  </button>
                </div>
              </div>
            );
          })}
        </div>
      )}
    </section>
  );
};
