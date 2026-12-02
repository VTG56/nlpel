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
      className="mt-8 bg-slate-900 border border-slate-800 rounded-2xl p-6 shadow-2xl space-y-4"
      data-testid="history-panel"
    >
      <div className="flex flex-wrap items-center justify-between gap-3 pb-3 border-b border-slate-800/80">
        <div className="flex items-center space-x-2.5">
          <div className="p-2 rounded-lg bg-indigo-600/10 border border-indigo-500/20 text-indigo-400">
            <History className="w-4 h-4" />
          </div>
          <div>
            <div className="flex items-center space-x-2">
              <h2 className="text-sm font-semibold text-white">Saved Analysis History</h2>
              <span className="text-[11px] px-2 py-0.5 rounded-full bg-slate-950 border border-slate-800 text-slate-300">
                {items.length}
              </span>
              {storageMode && (
                <span className="text-[10px] px-2 py-0.5 rounded-full bg-emerald-500/10 border border-emerald-500/20 text-emerald-300 font-mono">
                  {storageMode}
                </span>
              )}
            </div>
            <p className="text-xs text-slate-400">
              Session-scoped records saved when you click Save Analysis. Reopening restores saved outputs directly.
            </p>
          </div>
        </div>

        <button
          type="button"
          onClick={onRefresh}
          disabled={isLoading}
          className="px-3 py-1.5 rounded-lg bg-slate-800 hover:bg-slate-700 disabled:opacity-50 text-slate-200 text-xs font-medium inline-flex items-center space-x-1.5 border border-slate-700"
        >
          <RefreshCw className={`w-3.5 h-3.5 ${isLoading ? "animate-spin" : ""}`} />
          <span>Refresh</span>
        </button>
      </div>

      {error && (
        <div className="p-3.5 rounded-xl bg-amber-500/10 border border-amber-500/30 text-amber-200 text-xs flex items-start space-x-2.5">
          <AlertCircle className="w-4 h-4 text-amber-400 flex-shrink-0 mt-0.5" />
          <div>
            <p className="font-semibold">Analysis History Unavailable</p>
            <p className="text-amber-200/80 mt-0.5">
              {error} — You can still run propaganda analysis, neutral rewriting, argument graphs, and fallacy detection normally.
            </p>
          </div>
        </div>
      )}

      {isLoading && items.length === 0 ? (
        <div className="py-10 text-center space-y-2 text-slate-400 text-xs">
          <Loader2 className="w-5 h-5 animate-spin text-indigo-400 mx-auto" />
          <p>Loading saved session history...</p>
        </div>
      ) : items.length === 0 ? (
        <div className="py-8 text-center rounded-xl bg-slate-950/60 border border-slate-800/80 text-xs text-slate-400 space-y-1">
          <BookmarkCheck className="w-5 h-5 text-slate-500 mx-auto" />
          <p className="font-medium text-slate-300">No saved analyses in this session yet</p>
          <p className="text-slate-500">
            Analyze text or a document, then click Save Analysis to keep a snapshot here.
          </p>
        </div>
      ) : (
        <div className="space-y-3">
          {items.map((item) => {
            const isReopening = reopeningId === item.id;
            const isDeleting = deletingId === item.id;

            return (
              <div
                key={item.id}
                data-history-id={item.id}
                className="p-4 rounded-xl bg-slate-950/80 border border-slate-800 hover:border-slate-700 transition-colors flex flex-col sm:flex-row sm:items-center justify-between gap-4"
              >
                <div className="space-y-1.5 min-w-0 flex-1">
                  <div className="flex flex-wrap items-center gap-2">
                    <h3 className="text-sm font-semibold text-white truncate max-w-md">
                      {item.title}
                    </h3>
                    <span className="text-[10px] px-2 py-0.5 rounded bg-slate-900 border border-slate-700 text-slate-300 uppercase">
                      {item.input_type === "file" && item.filename ? item.filename : item.input_type}
                    </span>
                    <span className="text-[10px] px-2 py-0.5 rounded bg-amber-500/10 border border-amber-500/20 text-amber-300">
                      {item.span_count} spans
                    </span>
                    {item.has_rewrite && (
                      <span className="text-[10px] px-2 py-0.5 rounded bg-indigo-500/10 border border-indigo-500/20 text-indigo-300">
                        Rewrite
                      </span>
                    )}
                    {item.has_arguments && (
                      <span className="text-[10px] px-2 py-0.5 rounded bg-sky-500/10 border border-sky-500/20 text-sky-300">
                        Claims &amp; Graph
                      </span>
                    )}
                    {item.has_fallacies && (
                      <span className="text-[10px] px-2 py-0.5 rounded bg-violet-500/10 border border-violet-500/20 text-violet-300">
                        Fallacies
                      </span>
                    )}
                  </div>

                  <p className="text-xs text-slate-400 line-clamp-2">{item.preview_text}</p>

                  <div className="flex flex-wrap items-center gap-3 text-[11px] text-slate-500">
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
                    className="px-3 py-1.5 rounded-lg bg-indigo-600 hover:bg-indigo-500 disabled:opacity-50 text-white text-xs font-medium inline-flex items-center space-x-1.5"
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
                    className="px-3 py-1.5 rounded-lg bg-slate-800 hover:bg-rose-600/20 hover:border-rose-500/40 hover:text-rose-300 disabled:opacity-50 text-slate-300 text-xs font-medium inline-flex items-center space-x-1.5 border border-slate-700 transition-colors"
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
