
import React, { useState, useEffect } from "react";
import { Header } from "./components/Header";
import { InputSection } from "./components/InputSection";
import { ResultsSection } from "./components/ResultsSection";
import { checkHealth, extractDocument, analyzeText, rewriteText } from "./services/api";
import { AnalyzeResponse, RewriteResponse, DetectedSpan } from "./types";

export function App() {
  const [text, setText] = useState("");
  const [fileName, setFileName] = useState<string | null>(null);
  const [isLoading, setIsLoading] = useState(false);
  const [analysisResult, setAnalysisResult] = useState<AnalyzeResponse | null>(null);
  const [rewriteResult, setRewriteResult] = useState<RewriteResponse | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [backendHealthy, setBackendHealthy] = useState<boolean | null>(null);

  useEffect(() => {
    checkHealth()
      .then(() => setBackendHealthy(true))
      .catch(() => setBackendHealthy(false));
  }, []);

  const handleFileSelect = async (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    if (!file) return;
    setIsLoading(true);
    setError(null);
    try {
      const res = await extractDocument(file, undefined);
      setText(res.text);
      setFileName(file.name);
    } catch (err: any) {
      setError(err.message || "File extraction failed");
    } finally {
      setIsLoading(false);
    }
  };

  const handleAnalyze = async () => {
    if (!text.trim()) return;
    setIsLoading(true);
    setError(null);
    setAnalysisResult(null);
    setRewriteResult(null);

    try {
      const analysis = await analyzeText(text);
      setAnalysisResult(analysis);
    } catch (err: any) {
      setError(err.message || "Analysis failed");
    } finally {
      setIsLoading(false);
    }
  };

  const handleClear = () => {
    setText("");
    setFileName(null);
    setAnalysisResult(null);
    setRewriteResult(null);
    setError(null);
  };

  return (
    <div className="min-h-screen bg-slate-950 text-slate-100 flex flex-col font-sans">
      <Header isMock={true} backendHealthy={backendHealthy} />
      <main className="flex-1 max-w-7xl w-full mx-auto px-4 sm:px-6 lg:px-8 py-8">
        {!analysisResult ? (
          <>
            <InputSection
              text={text}
              onTextChange={setText}
              onFileSelect={handleFileSelect}
              onAnalyze={handleAnalyze}
              isLoading={isLoading}
              fileName={fileName}
              onClear={handleClear}
            />
            {error && (
              <div className="p-4 bg-red-500/10 border border-red-500/30 rounded-xl text-red-400 text-sm">
                {error}
              </div>
            )}
          </>
        ) : (
          <ResultsSection
            analysis={analysisResult}
            onReset={handleClear}
          />
        )}
      </main>
    </div>
  );
}

export default App;
