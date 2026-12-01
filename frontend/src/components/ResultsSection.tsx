import React, { useState } from 'react';
import { AnalyzeResponse } from '../types';
import { OriginalTextViewer } from './OriginalTextViewer';
import { TechniqueList } from './TechniqueList';
import { NeutralRewritePanel } from './NeutralRewritePanel';
import { ClaimEvidencePanel } from './ClaimEvidencePanel';
import { Legend } from './Legend';
import { FileText, Sparkles, ArrowLeft } from 'lucide-react';
import { motion, AnimatePresence } from 'framer-motion';

interface ResultsSectionProps {
  analysis: AnalyzeResponse;
  onReset: () => void;
}

export const ResultsSection: React.FC<ResultsSectionProps> = ({ analysis, onReset }) => {
  const [selectedSpanIndex, setSelectedSpanIndex] = useState<number | null>(null);
  const [activeTab, setActiveTab] = useState<'highlights' | 'rewrite' | 'arguments'>('highlights');

  return (
    <motion.div
      initial={{ opacity: 0, y: 12 }}
      animate={{ opacity: 1, y: 0 }}
      transition={{ duration: 0.3, ease: "easeOut" }}
      className="space-y-6"
    >
      {/* Top bar with back button and stats */}
      <div className="flex flex-col sm:flex-row items-start sm:items-center justify-between gap-4 bg-slate-900 border border-slate-800 rounded-2xl p-4 shadow-xl">
        <motion.button
          whileHover={{ scale: 1.02 }}
          whileTap={{ scale: 0.98 }}
          onClick={onReset}
          className="px-4 py-2 rounded-xl bg-slate-800 hover:bg-slate-700 text-slate-200 text-xs font-medium flex items-center space-x-2 transition-colors border border-slate-700 shadow-sm"
        >
          <ArrowLeft className="w-4 h-4 text-indigo-400" />
          <span>Analyze Another Article</span>
        </motion.button>

        <div className="flex items-center space-x-3 text-xs">
          <div className="px-3.5 py-2 rounded-xl bg-slate-950 border border-slate-800/80 text-slate-300 shadow-inner flex items-center space-x-2">
            <span className="text-slate-500">Model:</span>
            <span className="font-mono text-indigo-400 font-semibold">{analysis.model_version}</span>
          </div>
          <div className="px-3.5 py-2 rounded-xl bg-slate-950 border border-slate-800/80 text-slate-300 shadow-inner flex items-center space-x-2">
            <span className="text-slate-500">Detections:</span>
            <span className="font-bold text-amber-400">{analysis.detections.length} spans</span>
          </div>
        </div>
      </div>

      {/* Main Results Grid */}
      <div className="grid grid-cols-1 lg:grid-cols-12 gap-6">
        {/* Left / Main Panel: Original Article with Highlights */}
        <div className="lg:col-span-7 bg-slate-900 border border-slate-800 rounded-2xl p-6 shadow-2xl flex flex-col">
          <div className="flex items-center justify-between pb-4 border-b border-slate-800/80 mb-4">
            <div className="flex items-center space-x-2.5">
              <div className="p-2 rounded-lg bg-indigo-600/10 border border-indigo-500/20 text-indigo-400">
                <FileText className="w-4 h-4" />
              </div>
              <h3 className="font-semibold text-white tracking-wide text-sm">Original Article Analysis</h3>
            </div>

            {/* View Switcher Tabs */}
            <div className="flex bg-slate-950 p-1 rounded-xl border border-slate-800 shadow-inner">
              <button
                onClick={() => setActiveTab('highlights')}
                className={`relative px-3.5 py-1.5 rounded-lg text-xs font-medium transition-all ${
                  activeTab === 'highlights'
                    ? 'text-white'
                    : 'text-slate-400 hover:text-white'
                }`}
              >
                {activeTab === 'highlights' && (
                  <motion.div
                    layoutId="activeTabIndicator"
                    className="absolute inset-0 bg-indigo-600 rounded-lg shadow-md"
                    transition={{ type: "spring", stiffness: 400, damping: 30 }}
                  />
                )}
                <span className="relative z-10">Highlighted Text</span>
              </button>
              <button
                onClick={() => setActiveTab('rewrite')}
                className={`relative px-3.5 py-1.5 rounded-lg text-xs font-medium transition-all ${
                  activeTab === 'rewrite'
                    ? 'text-white'
                    : 'text-slate-400 hover:text-white'
                }`}
              >
                {activeTab === 'rewrite' && (
                  <motion.div
                    layoutId="activeTabIndicator"
                    className="absolute inset-0 bg-indigo-600 rounded-lg shadow-md"
                    transition={{ type: "spring", stiffness: 400, damping: 30 }}
                  />
                )}
                <span className="relative z-10">Neutral Rewrite</span>
              </button>
              <button
                onClick={() => setActiveTab('arguments')}
                className={`relative px-3.5 py-1.5 rounded-lg text-xs font-medium transition-all ${
                  activeTab === 'arguments'
                    ? 'text-white'
                    : 'text-slate-400 hover:text-white'
                }`}
              >
                {activeTab === 'arguments' && (
                  <motion.div
                    layoutId="activeTabIndicator"
                    className="absolute inset-0 bg-indigo-600 rounded-lg shadow-md"
                    transition={{ type: "spring", stiffness: 400, damping: 30 }}
                  />
                )}
                <span className="relative z-10">Claims &amp; Evidence</span>
              </button>
            </div>
          </div>

          <AnimatePresence mode="wait">
            {activeTab === 'highlights' ? (
              <motion.div
                key="highlights"
                initial={{ opacity: 0, x: -8 }}
                animate={{ opacity: 1, x: 0 }}
                exit={{ opacity: 0, x: 8 }}
                transition={{ duration: 0.2 }}
                className="flex-1 flex flex-col"
              >
                <Legend />
                <div className="bg-slate-950 border border-slate-800/80 rounded-xl p-5 flex-1 overflow-y-auto max-h-[600px] shadow-inner">
                  <OriginalTextViewer
                    text={analysis.original_text}
                    detections={analysis.detections}
                    selectedSpanIndex={selectedSpanIndex}
                    onSelectSpan={(idx) => setSelectedSpanIndex(idx)}
                  />
                </div>
              </motion.div>
            ) : activeTab === 'rewrite' ? (
              <motion.div
                key="rewrite"
                initial={{ opacity: 0, x: 8 }}
                animate={{ opacity: 1, x: 0 }}
                exit={{ opacity: 0, x: -8 }}
                transition={{ duration: 0.2 }}
                className="flex-1 flex flex-col"
              >
                <div className="bg-slate-950 border border-slate-800/80 rounded-xl p-5 flex-1 overflow-y-auto max-h-[600px] shadow-inner">
                  <NeutralRewritePanel
                    originalText={analysis.original_text}
                    detections={analysis.detections}
                  />
                </div>
              </motion.div>
            ) : (
              <motion.div
                key="arguments"
                initial={{ opacity: 0, x: 8 }}
                animate={{ opacity: 1, x: 0 }}
                exit={{ opacity: 0, x: -8 }}
                transition={{ duration: 0.2 }}
                className="flex-1 flex flex-col"
              >
                <div className="bg-slate-950 border border-slate-800/80 rounded-xl p-5 flex-1 overflow-y-auto max-h-[600px] shadow-inner">
                  <ClaimEvidencePanel originalText={analysis.original_text} />
                </div>
              </motion.div>
            )}
          </AnimatePresence>
        </div>

        {/* Right Panel: Techniques & Explanations */}
        <div className="lg:col-span-5 bg-slate-900 border border-slate-800 rounded-2xl p-6 shadow-2xl flex flex-col">
          <div className="flex items-center justify-between pb-4 border-b border-slate-800/80 mb-4">
            <div className="flex items-center space-x-2.5">
              <div className="p-2 rounded-lg bg-indigo-600/10 border border-indigo-500/20 text-indigo-400">
                <Sparkles className="w-4 h-4" />
              </div>
              <h3 className="font-semibold text-white tracking-wide text-sm">Techniques & Explanations</h3>
            </div>
            <span className="text-xs font-medium px-2.5 py-1 rounded-full bg-slate-950 text-indigo-400 border border-slate-800">
              {analysis.detections.length} flagged spans
            </span>
          </div>

          <div className="flex-1 overflow-y-auto max-h-[600px] pr-1">
            <TechniqueList
              detections={analysis.detections}
              selectedSpanIndex={selectedSpanIndex}
              onSelectSpan={(idx) => setSelectedSpanIndex(idx)}
            />
          </div>
        </div>
      </div>
    </motion.div>
  );
};
