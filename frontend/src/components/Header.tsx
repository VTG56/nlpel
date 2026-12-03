import React from "react";
import { BookOpen, History } from "lucide-react";

interface HeaderProps {
  isMock: boolean;
  backendHealthy: boolean | null;
  historyCount?: number;
  onShowHistory?: () => void;
}

export const Header: React.FC<HeaderProps> = ({
  isMock,
  backendHealthy,
  historyCount = 0,
  onShowHistory,
}) => {
  return (
    <header className="border-b border-[#E4DFD5] bg-[#FAF8F4]">
      <div className="max-w-7xl mx-auto px-4 sm:px-6 lg:px-8 h-16 flex items-center justify-between gap-4">
        <div className="flex items-center space-x-3">
          <div className="w-9 h-9 rounded-md bg-[#EEF3F8] border border-[#C8D5E3] flex items-center justify-center text-[#1E3A5F]">
            <BookOpen className="w-5 h-5" />
          </div>
          <div>
            <h1 className="font-serif text-xl font-semibold tracking-tight text-[#18181B]">
              RhetoricLens
            </h1>
            <p className="text-xs text-[#57534E] hidden sm:block">
              Rhetorical Manipulation, Argument Structure &amp; Fallacy Workbench
            </p>
          </div>
        </div>

        <div className="flex items-center space-x-3 text-xs">
          {isMock && (
            <span className="px-2.5 py-1 rounded border border-amber-300 bg-amber-50 text-amber-900 font-medium">
              Mock detector
            </span>
          )}

          {onShowHistory && (
            <button
              type="button"
              onClick={onShowHistory}
              className="px-3 py-1.5 rounded-md border border-[#D6CFC2] bg-white hover:bg-[#F3EFE7] text-[#18181B] font-medium inline-flex items-center space-x-1.5 transition-colors cursor-pointer"
            >
              <History className="w-3.5 h-3.5 text-[#1E3A5F]" />
              <span>History ({historyCount})</span>
            </button>
          )}

          <div
            className="hidden sm:flex items-center space-x-2 px-2.5 py-1.5 rounded-md border border-[#E4DFD5] bg-white text-[#57534E]"
            aria-live="polite"
          >
            <span
              className={`w-2 h-2 rounded-sm ${
                backendHealthy
                  ? "bg-emerald-600"
                  : backendHealthy === false
                  ? "bg-rose-600"
                  : "bg-amber-500"
              }`}
            />
            <span>
              {backendHealthy
                ? "API connected"
                : backendHealthy === false
                ? "API offline"
                : "Checking API"}
            </span>
          </div>
        </div>
      </div>
    </header>
  );
};
