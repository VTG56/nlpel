import React, { useCallback, useEffect, useMemo, useRef, useState } from "react";
import {
  Background,
  Controls,
  Handle,
  MarkerType,
  Position,
  ReactFlow,
  type Edge,
  type Node,
  type NodeProps,
  type ReactFlowInstance,
  type Viewport,
  useEdgesState,
  useNodesState,
} from "@xyflow/react";
import "@xyflow/react/dist/style.css";
import {
  Expand,
  Focus,
  GitBranch,
  Maximize2,
  Minimize2,
  MousePointerClick,
  X,
} from "lucide-react";
import { ArgumentGraph, ArgumentGraphNode, ArgumentRole } from "../types";
import {
  CARD_WIDTH,
  computeArgumentGraphLayout,
  selectEdgeHandles,
} from "../utils/argumentGraphLayout";

interface ArgumentGraphViewProps {
  graph: ArgumentGraph;
  originalText: string;
  selectedId: string | null;
  onSelectNode: (id: string | null) => void;
}

interface ArgumentNodeData extends Record<string, unknown> {
  node: ArgumentGraphNode;
  isSelected: boolean;
  isNeighbor: boolean;
  isDimmed: boolean;
}

const NODE_ROLE_STYLES: Record<
  ArgumentRole,
  {
    label: string;
    card: string;
    badge: string;
    dot: string;
  }
> = {
  main_claim: {
    label: "Main Claim",
    card: "bg-indigo-950/95 border-indigo-400 text-indigo-100",
    badge: "bg-indigo-500/20 text-indigo-200 border-indigo-400/40",
    dot: "bg-indigo-400",
  },
  claim: {
    label: "Claim",
    card: "bg-sky-950/95 border-sky-400 text-sky-100",
    badge: "bg-sky-500/20 text-sky-200 border-sky-400/40",
    dot: "bg-sky-400",
  },
  evidence: {
    label: "Evidence",
    card: "bg-emerald-950/95 border-emerald-400 text-emerald-100",
    badge: "bg-emerald-500/20 text-emerald-200 border-emerald-400/40",
    dot: "bg-emerald-400",
  },
  supporting_statement: {
    label: "Supporting",
    card: "bg-teal-950/95 border-teal-400 text-teal-100",
    badge: "bg-teal-500/20 text-teal-200 border-teal-400/40",
    dot: "bg-teal-400",
  },
  counterargument: {
    label: "Counterargument",
    card: "bg-rose-950/95 border-rose-400 text-rose-100",
    badge: "bg-rose-500/20 text-rose-200 border-rose-400/40",
    dot: "bg-rose-400",
  },
  unsupported_assertion: {
    label: "Unsupported",
    card: "bg-amber-950/95 border-amber-400 text-amber-100",
    badge: "bg-amber-500/20 text-amber-200 border-amber-400/40",
    dot: "bg-amber-400",
  },
};

const EDGE_COLORS: Record<string, string> = {
  supports: "#34d399",
  challenges: "#fb7185",
  elaborates: "#818cf8",
};

const HANDLE_CLASS = "!w-2 !h-2 !bg-slate-200 !border-slate-900 !opacity-80";

const ArgumentCustomNode: React.FC<NodeProps<Node<ArgumentNodeData>>> = ({ data }) => {
  const { node, isSelected, isNeighbor, isDimmed } = data;
  const style = NODE_ROLE_STYLES[node.role] ?? NODE_ROLE_STYLES.claim;
  const preview =
    node.text.length > 82 ? `${node.text.slice(0, 79).trimEnd()}...` : node.text;

  return (
    <div
      data-node-id={node.id}
      data-node-role={node.role}
      data-selected={isSelected ? "true" : "false"}
      data-dimmed={isDimmed ? "true" : "false"}
      style={{ width: CARD_WIDTH }}
      className={`rounded-xl border-2 px-3 py-2.5 shadow-lg cursor-pointer transition-all duration-150 ${
        style.card
      } ${
        isSelected
          ? "ring-2 ring-white shadow-indigo-500/40 scale-[1.03] opacity-100"
          : isNeighbor
          ? "ring-1 ring-slate-200/60 opacity-100"
          : isDimmed
          ? "opacity-25 saturate-50"
          : "opacity-100 hover:brightness-110"
      }`}
    >
      <Handle id="target-top" type="target" position={Position.Top} className={HANDLE_CLASS} />
      <Handle id="source-top" type="source" position={Position.Top} className={HANDLE_CLASS} />
      <Handle id="target-bottom" type="target" position={Position.Bottom} className={HANDLE_CLASS} />
      <Handle id="source-bottom" type="source" position={Position.Bottom} className={HANDLE_CLASS} />
      <Handle id="target-left" type="target" position={Position.Left} className={HANDLE_CLASS} />
      <Handle id="source-left" type="source" position={Position.Left} className={HANDLE_CLASS} />
      <Handle id="target-right" type="target" position={Position.Right} className={HANDLE_CLASS} />
      <Handle id="source-right" type="source" position={Position.Right} className={HANDLE_CLASS} />

      <div className="flex items-center justify-between gap-1.5 mb-1.5">
        <span
          className={`inline-flex items-center gap-1 px-2 py-0.5 rounded-md text-[10px] font-semibold border whitespace-nowrap ${style.badge}`}
        >
          <span className={`w-1.5 h-1.5 rounded-full flex-shrink-0 ${style.dot}`} />
          <span>{style.label}</span>
        </span>
        <span className="text-[10px] font-mono opacity-80 flex-shrink-0">{node.id}</span>
      </div>

      <p className="text-[11px] leading-snug text-slate-100/95 line-clamp-3">
        "{preview}"
      </p>
    </div>
  );
};

const nodeTypes = {
  argumentNode: ArgumentCustomNode,
};

export const ArgumentGraphView: React.FC<ArgumentGraphViewProps> = ({
  graph,
  originalText,
  selectedId,
  onSelectNode,
}) => {
  const containerRef = useRef<HTMLDivElement | null>(null);
  const rfInstanceRef = useRef<ReactFlowInstance<Node<ArgumentNodeData>, Edge> | null>(null);
  const savedViewportRef = useRef<Viewport | null>(null);
  const [isFullscreen, setIsFullscreen] = useState(false);
  const [fullscreenError, setFullscreenError] = useState<string | null>(null);

  const layout = useMemo(() => computeArgumentGraphLayout(graph), [graph]);

  const hasSelection = useMemo(
    () => Boolean(selectedId && graph.nodes.some((n) => n.id === selectedId)),
    [graph.nodes, selectedId]
  );

  const { connectedEdgeIds, connectedNodeIds } = useMemo(() => {
    const edgeIds = new Set<string>();
    const nodeIds = new Set<string>();
    if (hasSelection && selectedId) {
      nodeIds.add(selectedId);
      for (const edge of graph.edges) {
        if (edge.source === selectedId || edge.target === selectedId) {
          edgeIds.add(edge.id);
          nodeIds.add(edge.source);
          nodeIds.add(edge.target);
        }
      }
    }
    return { connectedEdgeIds: edgeIds, connectedNodeIds: nodeIds };
  }, [graph.edges, hasSelection, selectedId]);

  const initialNodes = useMemo<Node<ArgumentNodeData>[]>(
    () =>
      graph.nodes.map((node) => {
        const isSelected = hasSelection && node.id === selectedId;
        const isNeighbor = hasSelection && !isSelected && connectedNodeIds.has(node.id);
        const isDimmed = hasSelection && !connectedNodeIds.has(node.id);
        return {
          id: node.id,
          type: "argumentNode",
          position: layout.positions.get(node.id) ?? { x: 0, y: 0 },
          zIndex: isSelected ? 30 : isNeighbor ? 20 : 10,
          data: {
            node,
            isSelected,
            isNeighbor,
            isDimmed,
          },
        };
      }),
    [connectedNodeIds, graph.nodes, hasSelection, layout.positions, selectedId]
  );

  const initialEdges = useMemo<Edge[]>(
    () =>
      graph.edges.map((edge) => {
        const color = EDGE_COLORS[edge.relation] ?? "#94a3b8";
        const isConnected = hasSelection && connectedEdgeIds.has(edge.id);
        const isDimmed = hasSelection && !isConnected;
        const { sourceHandle, targetHandle } =
          layout.edgeHandles.get(edge.id) ??
          selectEdgeHandles(layout.positions.get(edge.source), layout.positions.get(edge.target));

        return {
          id: edge.id,
          source: edge.source,
          target: edge.target,
          sourceHandle,
          targetHandle,
          label: edge.relation,
          type: "smoothstep",
          pathOptions: { borderRadius: 16, offset: 24 },
          animated: edge.relation === "challenges" && !isDimmed,
          zIndex: isConnected ? 25 : 5,
          style: {
            stroke: color,
            strokeWidth: isConnected ? 2.8 : 2,
            opacity: isDimmed ? 0.16 : 1,
          },
          labelStyle: {
            fill: "#f8fafc",
            fontSize: 11,
            fontWeight: 600,
            opacity: isDimmed ? 0.2 : 1,
          },
          labelBgStyle: {
            fill: "#0f172a",
            fillOpacity: isDimmed ? 0.25 : 0.94,
            stroke: color,
            strokeWidth: isConnected ? 1.5 : 1,
            strokeOpacity: isDimmed ? 0.2 : 1,
          },
          labelBgPadding: [6, 3] as [number, number],
          labelBgBorderRadius: 6,
          markerEnd: {
            type: MarkerType.ArrowClosed,
            color,
            width: 18,
            height: 18,
          },
        };
      }),
    [connectedEdgeIds, graph.edges, hasSelection, layout.positions]
  );

  const [nodes, setNodes, onNodesChange] = useNodesState<Node<ArgumentNodeData>>(initialNodes);
  const [edges, setEdges, onEdgesChange] = useEdgesState(initialEdges);

  useEffect(() => {
    setNodes(initialNodes);
  }, [initialNodes, setNodes]);

  useEffect(() => {
    setEdges(initialEdges);
  }, [initialEdges, setEdges]);

  const isLargeGraph = useMemo(() => {
    const spanWidth = layout.bounds.maxX - layout.bounds.minX;
    return graph.nodes.length > 7 || spanWidth > 1050;
  }, [graph.nodes.length, layout.bounds.maxX, layout.bounds.minX]);

  const focusMainClaim = useCallback(
    (duration = 250) => {
      const instance = rfInstanceRef.current;
      if (!instance) return;

      if (!isLargeGraph) {
        instance.fitView({ padding: 0.18, duration });
        return;
      }

      const targetId = layout.mainNodeId ?? graph.nodes[0]?.id;
      const pos = targetId ? layout.positions.get(targetId) : undefined;
      if (!pos) {
        instance.fitView({ padding: 0.18, duration });
        return;
      }

      instance.setCenter(pos.x + CARD_WIDTH / 2, pos.y + 150, {
        zoom: 0.82,
        duration,
      });
    },
    [graph.nodes, isLargeGraph, layout.mainNodeId, layout.positions]
  );

  const handleFitView = useCallback(() => {
    rfInstanceRef.current?.fitView({ padding: 0.16, duration: 250 });
  }, []);

  useEffect(() => {
    const timer = window.setTimeout(() => focusMainClaim(0), 30);
    return () => window.clearTimeout(timer);
  }, [focusMainClaim]);

  useEffect(() => {
    const handleFullscreenChange = () => {
      const active = document.fullscreenElement === containerRef.current;
      setIsFullscreen(active);
      if (active) {
        setFullscreenError(null);
      }

      const vp = savedViewportRef.current;
      if (vp && rfInstanceRef.current) {
        window.requestAnimationFrame(() => {
          rfInstanceRef.current?.setViewport(vp, { duration: 0 });
        });
      }
    };

    document.addEventListener("fullscreenchange", handleFullscreenChange);
    return () => {
      document.removeEventListener("fullscreenchange", handleFullscreenChange);
    };
  }, []);

  const handleToggleFullscreen = useCallback(async () => {
    const container = containerRef.current;
    const currentViewport = rfInstanceRef.current?.getViewport();
    if (currentViewport) {
      savedViewportRef.current = currentViewport;
    }

    if (document.fullscreenElement === container) {
      try {
        await document.exitFullscreen();
      } catch {
        setFullscreenError("Unable to exit full screen.");
      }
      return;
    }

    if (!container || !document.fullscreenEnabled || !container.requestFullscreen) {
      setFullscreenError("Full screen is unavailable in this browser or context.");
      return;
    }

    try {
      setFullscreenError(null);
      await container.requestFullscreen();
    } catch {
      setFullscreenError("Full screen is unavailable or was blocked by the browser.");
    }
  }, []);

  const selectedNode = useMemo(
    () => graph.nodes.find((n) => n.id === selectedId) ?? null,
    [graph.nodes, selectedId]
  );

  if (!graph || graph.nodes.length === 0) {
    return (
      <div className="p-4 rounded-xl bg-slate-900/70 border border-slate-800 text-xs text-slate-400">
        No argument components or relations were detected to build an argument graph.
      </div>
    );
  }

  const exactWording = selectedNode
    ? selectedNode.start >= 0 &&
      selectedNode.end <= originalText.length &&
      selectedNode.start < selectedNode.end
      ? originalText.slice(selectedNode.start, selectedNode.end)
      : selectedNode.text
    : null;

  const selectedStyle = selectedNode
    ? NODE_ROLE_STYLES[selectedNode.role] ?? NODE_ROLE_STYLES.claim
    : null;

  return (
    <div
      ref={containerRef}
      className={
        isFullscreen
          ? "flex flex-col h-screen w-screen bg-slate-950 overflow-hidden"
          : "rounded-xl bg-slate-900/80 border border-slate-800 overflow-hidden"
      }
    >
      <div className="px-3.5 py-2.5 border-b border-slate-800 flex flex-wrap items-center justify-between gap-2 bg-slate-900/90 flex-shrink-0">
        <div className="flex items-center space-x-2 text-xs font-semibold text-slate-200">
          <GitBranch className="w-3.5 h-3.5 text-indigo-400" />
          <span>Argument Graph</span>
          <span className="text-[11px] font-normal text-slate-400">
            ({graph.nodes.length} nodes, {graph.edges.length} edges)
          </span>
        </div>

        <div className="flex flex-wrap items-center gap-2">
          <div className="flex flex-wrap items-center gap-2 text-[10px] text-slate-300 mr-1">
            <span className="inline-flex items-center gap-1">
              <span className="w-2 h-2 rounded-full bg-indigo-400" />
              Main Claim / Claim
            </span>
            <span className="inline-flex items-center gap-1">
              <span className="w-2 h-2 rounded-full bg-emerald-400" />
              Evidence
            </span>
            <span className="inline-flex items-center gap-1">
              <span className="w-2 h-2 rounded-full bg-rose-400" />
              Counterargument
            </span>
            <span className="inline-flex items-center gap-1">
              <span className="w-2 h-2 rounded-full bg-amber-400" />
              Unsupported
            </span>
          </div>

          <button
            type="button"
            onClick={() => focusMainClaim(250)}
            className="px-2 py-1 rounded-md bg-slate-800 hover:bg-slate-700 text-slate-200 border border-slate-700 text-[10px] font-medium inline-flex items-center gap-1"
            title="Center on Main Claim"
          >
            <Focus className="w-3 h-3 text-indigo-400" />
            <span>Main Claim</span>
          </button>

          <button
            type="button"
            onClick={handleFitView}
            className="px-2 py-1 rounded-md bg-slate-800 hover:bg-slate-700 text-slate-200 border border-slate-700 text-[10px] font-medium inline-flex items-center gap-1"
            title="Fit Entire Graph"
          >
            <Maximize2 className="w-3 h-3 text-sky-400" />
            <span>Fit View</span>
          </button>

          <button
            type="button"
            onClick={handleToggleFullscreen}
            className="px-2 py-1 rounded-md bg-slate-800 hover:bg-slate-700 text-slate-200 border border-slate-700 text-[10px] font-medium inline-flex items-center gap-1"
            title={isFullscreen ? "Exit Full Screen" : "Full Screen"}
          >
            {isFullscreen ? (
              <Minimize2 className="w-3 h-3 text-amber-400" />
            ) : (
              <Expand className="w-3 h-3 text-emerald-400" />
            )}
            <span>{isFullscreen ? "Exit Full Screen" : "Full Screen"}</span>
          </button>
        </div>
      </div>

      {fullscreenError && (
        <div className="px-3.5 py-2 border-b border-amber-500/30 bg-amber-500/10 text-amber-200 text-[11px] flex items-center justify-between gap-2 flex-shrink-0">
          <span>{fullscreenError}</span>
          <button
            type="button"
            onClick={() => setFullscreenError(null)}
            className="text-amber-300 hover:text-amber-100"
            aria-label="Dismiss full screen message"
          >
            <X className="w-3.5 h-3.5" />
          </button>
        </div>
      )}

      <div
        className={isFullscreen ? "flex-1 min-h-0 w-full bg-slate-950" : "h-[460px] w-full bg-slate-950"}
        data-testid="argument-graph-canvas"
      >
        <ReactFlow
          nodes={nodes}
          edges={edges}
          onNodesChange={onNodesChange}
          onEdgesChange={onEdgesChange}
          nodeTypes={nodeTypes}
          onInit={(instance) => {
            rfInstanceRef.current = instance;
            focusMainClaim(0);
            savedViewportRef.current = instance.getViewport();
          }}
          onMoveEnd={(_, viewport) => {
            savedViewportRef.current = viewport;
          }}
          onNodeClick={(_, node) => onSelectNode(node.id === selectedId ? null : node.id)}
          onPaneClick={() => onSelectNode(null)}
          minZoom={0.2}
          maxZoom={2}
          panOnDrag
          zoomOnScroll
          proOptions={{ hideAttribution: true }}
        >
          <Background color="#334155" gap={18} />
          <Controls
            showInteractive={false}
            className="!bg-slate-900 !border-slate-700 !text-slate-200 [&>button]:!bg-slate-900 [&>button]:!border-slate-700 [&>button]:!text-slate-200 [&>button:hover]:!bg-slate-800"
          />
        </ReactFlow>
      </div>

      <div
        className={`px-3.5 py-2.5 border-t border-slate-800 bg-slate-950/90 text-xs flex-shrink-0 ${
          isFullscreen ? "max-h-36 overflow-y-auto" : ""
        }`}
        data-testid="selected-graph-node-detail"
      >
        {selectedNode && selectedStyle ? (
          <div className="space-y-1">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <div className="flex flex-wrap items-center gap-2">
                <span
                  className={`inline-flex items-center gap-1 px-2 py-0.5 rounded border text-[10px] font-semibold ${selectedStyle.badge}`}
                >
                  <span className={`w-1.5 h-1.5 rounded-full ${selectedStyle.dot}`} />
                  <span>{selectedStyle.label}</span>
                </span>
                <span className="font-mono text-[11px] text-slate-400">
                  {selectedNode.id} [{selectedNode.start}:{selectedNode.end}]
                </span>
              </div>
              <button
                type="button"
                onClick={() => onSelectNode(null)}
                className="text-[11px] text-slate-400 hover:text-slate-200 inline-flex items-center gap-1"
              >
                <X className="w-3 h-3" />
                <span>Clear focus</span>
              </button>
            </div>
            <p className="text-slate-100 leading-relaxed" data-testid="selected-node-exact-text">
              "{exactWording}"
            </p>
          </div>
        ) : (
          <div className="flex items-center space-x-2 text-slate-400">
            <MousePointerClick className="w-3.5 h-3.5 text-indigo-400" />
            <span>
              Click any node to highlight its branch and view its exact wording from the source text.
            </span>
          </div>
        )}
      </div>
    </div>
  );
};
