import React, { useRef } from "react";
import { FileText, Loader2, Trash2, Upload } from "lucide-react";

interface InputSectionProps {
  text: string;
  onTextChange: (val: string) => void;
  onFileSelect: (e: React.ChangeEvent<HTMLInputElement>) => void;
  onAnalyze: () => void;
  isLoading: boolean;
  fileName: string | null;
  onClear: () => void;
}

export const InputSection: React.FC<InputSectionProps> = ({
  text,
  onTextChange,
  onFileSelect,
  onAnalyze,
  isLoading,
  fileName,
  onClear,
}) => {
  const textareaRef = useRef<HTMLTextAreaElement | null>(null);
  const fileInputRef = useRef<HTMLInputElement | null>(null);

  return (
    <section
      aria-label="Article Input"
      className="bg-white border border-[#E4DFD5] rounded-lg p-5 sm:p-6"
    >
      <div className="flex flex-wrap items-center justify-between gap-2 mb-3">
        <div className="flex items-center gap-2">
          <label
            htmlFor="article-text-input"
            className="text-sm font-semibold text-[#18181B]"
          >
            Source Text
          </label>
          {fileName && (
            <span className="text-xs px-2 py-0.5 rounded border border-[#D6CFC2] bg-[#F3EFE7] text-[#18181B] font-mono">
              {fileName}
            </span>
          )}
        </div>

        <div className="flex items-center gap-3">
          <button
            type="button"
            onClick={() => textareaRef.current?.focus()}
            className="text-xs font-medium text-[#1E3A5F] hover:underline inline-flex items-center gap-1 cursor-pointer"
          >
            <FileText className="w-3.5 h-3.5" />
            <span>Paste Text</span>
          </button>

          {(text || fileName) && (
            <button
              type="button"
              onClick={onClear}
              className="text-xs text-[#57534E] hover:text-rose-700 inline-flex items-center gap-1 cursor-pointer"
            >
              <Trash2 className="w-3.5 h-3.5" />
              <span>Clear</span>
            </button>
          )}
        </div>
      </div>

      <textarea
        id="article-text-input"
        ref={textareaRef}
        value={text}
        onChange={(e) => onTextChange(e.target.value)}
        placeholder="Paste an article, editorial, speech, or argument here..."
        className="w-full min-h-[260px] bg-[#FAF8F4] border border-[#D6CFC2] rounded-md p-4 font-serif text-[16px] leading-relaxed text-[#18181B] placeholder-[#8C857B] focus:outline-none focus:border-[#1E3A5F] resize-y"
      />

      <div className="mt-4 pt-4 border-t border-[#EAE5DC] flex flex-col sm:flex-row sm:items-center justify-between gap-3">
        <div className="flex flex-wrap items-center gap-3">
          <input
            ref={fileInputRef}
            type="file"
            accept=".pdf,.docx,.txt"
            onChange={onFileSelect}
            className="hidden"
            aria-label="Upload PDF, DOCX, or TXT document"
          />
          <button
            type="button"
            onClick={() => fileInputRef.current?.click()}
            disabled={isLoading}
            className="px-3.5 py-2 rounded-md border border-[#D6CFC2] bg-[#FAF8F4] hover:bg-[#F3EFE7] disabled:opacity-50 text-xs font-medium text-[#18181B] inline-flex items-center gap-2 cursor-pointer"
          >
            <Upload className="w-3.5 h-3.5 text-[#1E3A5F]" />
            <span>Upload Document (.pdf, .docx, .txt)</span>
          </button>

          <span className="text-xs text-[#57534E] font-mono">
            {text.length.toLocaleString()} chars
          </span>
        </div>

        <button
          type="button"
          onClick={onAnalyze}
          disabled={isLoading || !text.trim()}
          className="px-6 py-2.5 rounded-md bg-[#1E3A5F] hover:bg-[#162C49] disabled:bg-[#E4DFD5] disabled:text-[#8C857B] text-white text-sm font-medium inline-flex items-center justify-center gap-2 transition-colors cursor-pointer disabled:cursor-not-allowed"
        >
          {isLoading && <Loader2 className="w-4 h-4 animate-spin" />}
          <span>{isLoading ? "Analyzing..." : "Analyze"}</span>
        </button>
      </div>
    </section>
  );
};
