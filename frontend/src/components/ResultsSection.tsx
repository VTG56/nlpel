import React, { useState } from 'react';
import { AnalyzeResponse } from '../types';
import { OriginalTextViewer } from './OriginalTextViewer';
import { TechniqueList } from './TechniqueList';
import { NeutralRewritePanel } from './NeutralRewritePanel';
import { Legend } from './Legend';
import { FileText, Sparkles, Sliders, ArrowLeft } from 'lucide-react';

interface ResultsSectionProps {
  analysis: AnalyzeResponse;
  onReset: () => void;
}

export const ResultsSection: React.FC<ResultsSectionProps> = ({ analysis, onReset }) => {
  const [selectedSpanIndex, setSelectedSpanIndex] = useState<number | null>(null);
  const [activeTab, setActiveTab] = useState<'highlights' | 'rewrite'>('highlights');

  return (
    <div className="space-y-6">
      {/* Top bar with back button and stats */}
      <div className="flex flex-col sm:flex-row items-start sm:items-center justify-between gap-4 bg-slate-900 border border-slate-800 rounded-2xl p-4 shadow-lg">
        <button
          onClick={onReset}
          className="px-3.5 py-2 rounded-xl bg-slate-800 hover:bg-slate-700 text-slate-200 text-xs font-medium flex items-center space-x-2 transition-colors border border-slate-700"
        >
          <ArrowLeft className="w-4 h-4" />
          <span>Analyze Another Article</span>
        </button>

        <div className="flex items-center space-x-4 text-xs">
          <div className="px-3 py-1.5 rounded-lg bg-slate-950 border border-slate-800 text-slate-300">
            <span className="text-slate-500 mr-1.5">Model:</span>
            <span className="font-mono text-indigo-400">{analysis.model_version}</span>
          </div>
          <div className="px-3 py-1.5 rounded-lg bg-slate-950 border border-slate-800 text-slate-300">
            <span className="text-slate-500 mr-1.5">Detections:</span>
            <span className="font-semibold text-amber-400">{analysis.detections.length} spans</span>
          </div>
        </div>
      </div>

      {/* Main Results Grid */}
      <div className="grid grid-cols-1 lg:grid-cols-12 gap-6">
        {/* Left / Main Panel: Original Article with Highlights */}
        <div className="lg:col-span-7 bg-slate-900 border border-slate-800 rounded-2xl p-6 shadow-xl flex flex-col">
          <div className="flex items-center justify-between pb-4 border-b border-slate-800 mb-4">
            <div className="flex items-center space-x-2">
              <FileText className="w-5 h-5 text-indigo-400" />
              <h3 className="font-semibold text-white">Original Article Analysis</h3>
            </div>

            {/* View Switcher Tabs */}
            <div className="flex bg-slate-950 p-1 rounded-xl border border-slate-800">
              <button
                onClick={() => setActiveTab('highlights')}
                className={`px-3 py-1.5 rounded-lg text-xs font-medium transition-all ${
                  activeTab === 'highlights'
                    ? 'bg-indigo-600 text-white shadow'
                    : 'text-slate-400 hover:text-white'
                }`}
              >
                Highlighted Text
              </button>
              <button
                onClick={() => setActiveTab('rewrite')}
                className={`px-3 py-1.5 rounded-lg text-xs font-medium transition-all ${
                  activeTab === 'rewrite'
                    ? 'bg-indigo-600 text-white shadow'
                    : 'text-slate-400 hover:text-white'
                }`}
              >
                Neutral Rewrite
              </button>
            </div>
          </div>

          {activeTab === 'highlights' ? (
            <div className="flex-1 flex flex-col">
              <Legend />
              <div className="bg-slate-950 border border-slate-800 rounded-xl p-5 flex-1 overflow-y-auto max-h-[600px]">
                <OriginalTextViewer
                  text={analysis.original_text}
                  detections={analysis.detections}
                  selectedSpanIndex={selectedSpanIndex}
                  onSelectSpan={(idx) => setSelectedSpanIndex(idx)}
                />
              </div>
            </div>
          ) : (
            <div className="flex-1 flex flex-col">
              <div className="bg-slate-950 border border-slate-800 rounded-xl p-5 flex-1 overflow-y-auto max-h-[600px]">
                <NeutralRewritePanel
                  originalText={analysis.original_text}
                  detections={analysis.detections}
                />
              </div>
            </div>
          )}
        </div>

        {/* Right Panel: Techniques & Explanations */}
        <div className="lg:col-span-5 bg-slate-900 border border-slate-800 rounded-2xl p-6 shadow-xl flex flex-col">
          <div className="flex items-center justify-between pb-4 border-b border-slate-800 mb-4">
            <div className="flex items-center space-x-2">
              <Sparkles className="w-5 h-5 text-indigo-400" />
              <h3 className="font-semibold text-white">Techniques & Explanations</h3>
            </div>
            <span className="text-xs text-slate-400">
              {analysis.detections.length} flagged spans
            </span>
          </div>

          <div className="flex-1 overflow-y-auto max-h-[600px]">
            <TechniqueList
              detections={analysis.detections}
              selectedSpanIndex={selectedSpanIndex}
              onSelectSpan={(idx) => setSelectedSpanIndex(idx)}
            />
          </div>
        </div>
      </div>
    </div>
  );
};
