import React, { useCallback, useEffect, useState } from "react";
import { Header } from "./components/Header";
import { HistoryPanel } from "./components/HistoryPanel";
import { InputSection } from "./components/InputSection";
import { ResultsSection } from "./components/ResultsSection";
import {
  analyzeText,
  checkHealth,
  deleteAnalysisHistoryItem,
  extractDocument,
  fetchHistory,
  getAnalysisHistoryItem,
  saveAnalysisHistory,
} from "./services/api";
import {
  AnalyzeResponse,
  ArgumentExtractResponse,
  FallacyDetectResponse,
  HistorySummaryItem,
  RewriteResponse,
} from "./types";

export function App() {
  const [text, setText] = useState("");
  const [fileName, setFileName] = useState<string | null>(null);
  const [inputType, setInputType] = useState<"pasted" | "file">("pasted");
  const [isLoading, setIsLoading] = useState(false);
  const [analysisResult, setAnalysisResult] = useState<AnalyzeResponse | null>(null);
  const [rewriteResult, setRewriteResult] = useState<RewriteResponse | null>(null);
  const [argumentsResult, setArgumentsResult] = useState<ArgumentExtractResponse | null>(null);
  const [fallaciesResult, setFallaciesResult] = useState<FallacyDetectResponse | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [backendHealthy, setBackendHealthy] = useState<boolean | null>(null);

  const [historyItems, setHistoryItems] = useState<HistorySummaryItem[]>([]);
  const [historyStorageMode, setHistoryStorageMode] = useState<string | null>(null);
  const [historyLoading, setHistoryLoading] = useState(false);
  const [historyError, setHistoryError] = useState<string | null>(null);
  const [isSaving, setIsSaving] = useState(false);
  const [savedRecordId, setSavedRecordId] = useState<string | null>(null);
  const [saveError, setSaveError] = useState<string | null>(null);
  const [reopeningId, setReopeningId] = useState<string | null>(null);
  const [deletingId, setDeletingId] = useState<string | null>(null);

  const loadHistory = useCallback(async () => {
    setHistoryLoading(true);
    setHistoryError(null);
    try {
      const res = await fetchHistory();
      setHistoryItems(res.items);
      setHistoryStorageMode(res.storage_mode);
    } catch (err: any) {
      setHistoryError(err.message || "History storage unavailable");
    } finally {
      setHistoryLoading(false);
    }
  }, []);

  useEffect(() => {
    checkHealth()
      .then(() => setBackendHealthy(true))
      .catch(() => setBackendHealthy(false));
    loadHistory();
  }, [loadHistory]);

  const handleFileSelect = async (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    if (!file) return;
    setIsLoading(true);
    setError(null);
    try {
      const res = await extractDocument(file, undefined);
      setText(res.text);
      setFileName(file.name);
      setInputType("file");
    } catch (err: any) {
      setError(err.message || "File extraction failed");
    } finally {
      setIsLoading(false);
    }
  };

  const handleTextChange = (val: string) => {
    setText(val);
    if (!fileName) {
      setInputType("pasted");
    }
  };

  const handleAnalyze = async () => {
    if (!text.trim()) return;
    setIsLoading(true);
    setError(null);
    setAnalysisResult(null);
    setRewriteResult(null);
    setArgumentsResult(null);
    setFallaciesResult(null);
    setSavedRecordId(null);
    setSaveError(null);

    try {
      const analysis = await analyzeText(text);
      setAnalysisResult(analysis);
    } catch (err: any) {
      setError(err.message || "Analysis failed");
    } finally {
      setIsLoading(false);
    }
  };

  const handleSaveAnalysis = async () => {
    if (!analysisResult) return;
    setIsSaving(true);
    setSaveError(null);
    try {
      const saved = await saveAnalysisHistory({
        original_text: analysisResult.original_text,
        input_type: inputType,
        filename: fileName,
        analysis: analysisResult,
        neutral_rewrite: rewriteResult,
        arguments: argumentsResult,
        fallacies: fallaciesResult,
      });
      setSavedRecordId(saved.id);
      await loadHistory();
    } catch (err: any) {
      setSaveError(err.message || "Failed to save analysis");
    } finally {
      setIsSaving(false);
    }
  };

  const handleReopenHistory = async (id: string) => {
    setReopeningId(id);
    setError(null);
    setSaveError(null);
    try {
      const record = await getAnalysisHistoryItem(id);
      setText(record.original_text);
      setFileName(record.filename ?? null);
      setInputType(record.input_type === "file" ? "file" : "pasted");
      setAnalysisResult(record.analysis);
      setRewriteResult(record.neutral_rewrite ?? null);
      setArgumentsResult(record.arguments ?? null);
      setFallaciesResult(record.fallacies ?? null);
      setSavedRecordId(record.id);
    } catch (err: any) {
      setHistoryError(err.message || "Failed to reopen saved analysis");
    } finally {
      setReopeningId(null);
    }
  };

  const handleDeleteHistory = async (id: string) => {
    setDeletingId(id);
    setHistoryError(null);
    try {
      await deleteAnalysisHistoryItem(id);
      setHistoryItems((prev) => prev.filter((item) => item.id !== id));
      if (savedRecordId === id) {
        setSavedRecordId(null);
      }
    } catch (err: any) {
      setHistoryError(err.message || "Failed to delete saved analysis");
    } finally {
      setDeletingId(null);
    }
  };

  const handleClear = () => {
    setText("");
    setFileName(null);
    setInputType("pasted");
    setAnalysisResult(null);
    setRewriteResult(null);
    setArgumentsResult(null);
    setFallaciesResult(null);
    setSavedRecordId(null);
    setSaveError(null);
    setError(null);
  };

  const handleShowHistory = () => {
    setAnalysisResult(null);
    setSaveError(null);
    loadHistory();
  };

  return (
    <div className="min-h-screen bg-[#FAF8F4] text-[#18181B] flex flex-col font-sans">
      <Header
        isMock={analysisResult?.is_mock ?? false}
        backendHealthy={backendHealthy}
        historyCount={historyItems.length}
        onShowHistory={analysisResult ? handleShowHistory : undefined}
      />
      <main className="flex-1 max-w-7xl w-full mx-auto px-4 sm:px-6 lg:px-8 py-6 sm:py-8">
        {!analysisResult ? (
          <>
            <InputSection
              text={text}
              onTextChange={handleTextChange}
              onFileSelect={handleFileSelect}
              onAnalyze={handleAnalyze}
              isLoading={isLoading}
              fileName={fileName}
              onClear={handleClear}
            />
            {error && (
              <div
                role="alert"
                className="mt-4 p-4 bg-rose-50 border border-rose-300 rounded-md text-rose-900 text-sm"
              >
                {error}
              </div>
            )}
            <HistoryPanel
              items={historyItems}
              storageMode={historyStorageMode}
              isLoading={historyLoading}
              error={historyError}
              reopeningId={reopeningId}
              deletingId={deletingId}
              onRefresh={loadHistory}
              onReopen={handleReopenHistory}
              onDelete={handleDeleteHistory}
            />
          </>
        ) : (
          <ResultsSection
            analysis={analysisResult}
            onReset={handleClear}
            initialRewrite={rewriteResult}
            initialArguments={argumentsResult}
            initialFallacies={fallaciesResult}
            onRewriteLoaded={setRewriteResult}
            onArgumentsLoaded={setArgumentsResult}
            onFallaciesLoaded={setFallaciesResult}
            onSaveAnalysis={handleSaveAnalysis}
            isSaving={isSaving}
            savedRecordId={savedRecordId}
            saveError={saveError}
          />
        )}
      </main>
    </div>
  );
}

export default App;
