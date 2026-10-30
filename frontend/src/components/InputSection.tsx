
import React from "react";
import { FileText, Upload, Trash2 } from "lucide-react";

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
  return (
    <div className="bg-gray-900 border border-gray-800 rounded-2xl p-6 shadow-xl mb-8">
      <div className="flex flex-col md:flex-row gap-6">
        <div className="flex-1">
          <div className="flex justify-between items-center mb-2">
            <label className="text-sm font-medium text-gray-300 flex items-center gap-2">
              <FileText className="w-4 h-4 text-blue-400" />
              Article Text
            </label>
            {text && (
              <button
                onClick={onClear}
                className="text-xs text-gray-400 hover:text-red-400 flex items-center gap-1 transition-colors"
              >
                <Trash2 className="w-3 h-3" /> Clear
              </button>
            )}
          </div>
          <textarea
            value={text}
            onChange={(e) => onTextChange(e.target.value)}
            placeholder="Paste news article, editorial, or persuasive text here..."
            className="w-full h-48 bg-gray-950 border border-gray-800 rounded-xl p-4 text-gray-100 placeholder-gray-600 focus:outline-none focus:ring-2 focus:ring-blue-500 font-mono text-sm resize-y"
          />
        </div>
        <div className="w-full md:w-80 flex flex-col justify-between">
          <div>
            <label className="text-sm font-medium text-gray-300 block mb-2 flex items-center gap-2">
              <Upload className="w-4 h-4 text-blue-400" />
              Upload Document (.pdf, .docx, .txt)
            </label>
            <label className="border-2 border-dashed border-gray-800 hover:border-blue-500/50 rounded-xl p-6 flex flex-col items-center justify-center cursor-pointer bg-gray-950/50 transition-colors h-36">
              <Upload className="w-8 h-8 text-gray-500 mb-2" />
              <span className="text-xs text-gray-300 text-center font-medium">
                {fileName ? fileName : "Click to upload file"}
              </span>
              <span className="text-[10px] text-gray-500 mt-1">PDF, DOCX, TXT</span>
              <input
                type="file"
                accept=".pdf,.docx,.txt"
                onChange={onFileSelect}
                className="hidden"
              />
            </label>
          </div>
          <button
            onClick={onAnalyze}
            disabled={isLoading || !text.trim()}
            className="w-full mt-4 py-3 bg-blue-600 hover:bg-blue-500 disabled:bg-gray-800 disabled:text-gray-600 font-semibold text-white rounded-xl transition-all shadow-lg shadow-blue-600/20 cursor-pointer disabled:cursor-not-allowed"
          >
            {isLoading ? "Analyzing..." : "Analyze Rhetoric"}
          </button>
        </div>
      </div>
    </div>
  );
};
