import React from 'react';
import { ShieldAlert, Cpu, History } from 'lucide-react';

interface HeaderProps {
  isMock: boolean;
  backendHealthy: boolean | null;
  historyCount?: number;
  onShowHistory?: () => void;
}

export const Header: React.FC<HeaderProps> = ({
  backendHealthy,
  historyCount = 0,
  onShowHistory,
}) => {
  return (
    <header className="border-b border-slate-800 bg-slate-900/60 backdrop-blur sticky top-0 z-30">
      <div className="max-w-7xl mx-auto px-4 sm:px-6 lg:px-8 h-16 flex items-center justify-between">
        <div className="flex items-center space-x-3">
          <div className="w-10 h-10 rounded-xl bg-indigo-600/20 border border-indigo-500/30 flex items-center justify-center text-indigo-400 shadow-inner">
            <ShieldAlert className="w-6 h-6" />
          </div>
          <div>
            <div className="flex items-center space-x-2">
              <h1 className="text-xl font-bold tracking-tight text-white">RhetoricLens</h1>
              <span className="text-xs px-2 py-0.5 rounded-full bg-indigo-500/10 text-indigo-400 border border-indigo-500/20 font-medium">
                MVP
              </span>
            </div>
            <p className="text-xs text-slate-400 hidden sm:block">
              Propaganda, Rhetorical Manipulation, & Neutral Rewriting Analyzer
            </p>
          </div>
        </div>

        <div className="flex items-center space-x-3">
          {onShowHistory && (
            <button
              type="button"
              onClick={onShowHistory}
              className="flex items-center space-x-1.5 text-xs px-3 py-1.5 rounded-lg bg-slate-800/80 hover:bg-slate-700 border border-slate-700/60 text-slate-200 transition-colors"
            >
              <History className="w-3.5 h-3.5 text-indigo-400" />
              <span>History ({historyCount})</span>
            </button>
          )}

          {/* Backend Status indicator */}
          <div className="hidden md:flex items-center space-x-2 text-xs px-3 py-1.5 rounded-lg bg-slate-800/80 border border-slate-700/60">
            <span className={`w-2 h-2 rounded-full ${backendHealthy ? 'bg-emerald-400 animate-pulse' : backendHealthy === false ? 'bg-rose-500' : 'bg-amber-400'}`} />
            <span className="text-slate-300">
              {backendHealthy ? 'Backend Connected' : backendHealthy === false ? 'Backend Offline' : 'Checking...'}
            </span>
          </div>

          {/* Model Mode Badge */}
          <div className="flex items-center space-x-1.5 text-xs px-3 py-1.5 rounded-lg bg-amber-500/10 border border-amber-500/20 text-amber-300">
            <Cpu className="w-3.5 h-3.5" />
            <span className="font-medium">Model: DeBERTa</span>
          </div>
        </div>
      </div>
    </header>
  );
};
