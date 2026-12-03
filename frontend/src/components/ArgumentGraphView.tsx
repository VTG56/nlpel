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
    card: "bg-white border-[#1E3A5F] text-[#18181B]",
    badge: "bg-[#EEF3F8] text-[#1E3A5F] border-[#C8D5E3]",
    dot: "bg-[#1E3A5F]",
  },
  claim: {
    label: "Claim",
    card: "bg-white border-sky-700 text-[#18181B]",
    badge: "bg-sky-50 text-sky-900 border-sky-300",
    dot: "bg-sky-700",
  },
  evidence: {
    label: "Evidence",
    card: "bg-white border-emerald-700 text-[#18181B]",
    badge: "bg-emerald-50 text-emerald-900 border-emerald-300",
    dot: "bg-emerald-700",
  },
  supporting_statement: {
    label: "Supporting",
    card: "bg-white border-teal-700 text-[#18181B]",
    badge: "bg-teal-50 text-teal-900 border-teal-300",
    dot: "bg-teal-700",
  },
  counterargument: {
    label: "Counterargument",
    card: "bg-white border-rose-700 text-[#18181B]",
    badge: "bg-rose-50 text-rose-900 border-rose-300",
    dot: "bg-rose-700",
  },
  unsupported_assertion: {
    label: "Unsupported",
    card: "bg-white border-amber-700 text-[#18181B]",
    badge: "bg-amber-50 text-amber-900 border-amber-300",
    dot: "bg-amber-700",
  },
};

const EDGE_COLORS: Record<string, string> = {
  supports: "#047857",
  challenges: "#BE123C",
  elaborates: "#1E3A5F",
};

const HANDLE_CLASS = "!w-2 !h-2 !bg-[#1E3A5F] !border-white";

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
      className={`rounded-md border-2 px-3 py-2.5 shadow-sm cursor-pointer ${
        style.card
      } ${
        isSelected
          ? "ring-2 ring-[#1E3A5F] shadow-md opacity-100"
          : isNeighbor
          ? "ring-1 ring-[#78716C] opacity-100"
          : isDimmed
          ? "opacity-25"
          : "opacity-100 hover:bg-[#FAF8F4]"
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
          className={`inline-flex items-center gap-1 px-2 py-0.5 rounded text-[10px] font-semibold border whitespace-nowrap ${style.badge}`}
        >
          <span className={`w-1.5 h-1.5 rounded-sm flex-shrink-0 ${style.dot}`} />
          <span>{style.label}</span>
        </span>
        <span className="text-[10px] font-mono text-[#57534E] flex-shrink-0">{node.id}</span>
      </div>

      <p className="font-serif text-[12px] leading-snug text-[#18181B] line-clamp-3">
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
        const color = EDGE_COLORS[edge.relation] ?? "#57534E";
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
          animated: false,
          zIndex: isConnected ? 25 : 5,
          style: {
            stroke: color,
            strokeWidth: isConnected ? 2.6 : 1.8,
            opacity: isDimmed ? 0.18 : 1,
          },
          labelStyle: {
            fill: "#18181B",
            fontSize: 11,
            fontWeight: 600,
            opacity: isDimmed ? 0.25 : 1,
          },
          labelBgStyle: {
            fill: "#FFFFFF",
            fillOpacity: isDimmed ? 0.35 : 0.96,
            stroke: color,
            strokeWidth: isConnected ? 1.5 : 1,
            strokeOpacity: isDimmed ? 0.25 : 1,
          },
          labelBgPadding: [6, 3] as [number, number],
          labelBgBorderRadius: 4,
          markerEnd: {
            type: MarkerType.ArrowClosed,
            color,
            width: 18,
            height: 18,
          },
        };
      }),
    [connectedEdgeIds, graph.edges, hasSelection, layout.edgeHandles, layout.positions]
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
    (duration = 0) => {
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
    rfInstanceRef.current?.fitView({ padding: 0.16, duration: 0 });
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
      <div className="p-4 rounded-md bg-[#FAF8F4] border border-[#E4DFD5] text-xs text-[#57534E]">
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
          ? "flex flex-col h-screen w-screen bg-[#FAF8F4] overflow-hidden"
          : "rounded-md bg-white border border-[#D6CFC2] overflow-hidden"
      }
    >
      <div className="px-4 py-2.5 border-b border-[#E4DFD5] flex flex-wrap items-center justify-between gap-2 bg-[#FAF8F4] flex-shrink-0">
        <div className="flex items-center space-x-2 text-xs font-semibold text-[#18181B]">
          <GitBranch className="w-3.5 h-3.5 text-[#1E3A5F]" />
          <span>Argument Graph</span>
          <span className="text-[11px] font-normal text-[#57534E]">
            ({graph.nodes.length} nodes, {graph.edges.length} edges)
          </span>
        </div>

        <div className="flex flex-wrap items-center gap-2">
          <div className="flex flex-wrap items-center gap-2.5 text-[11px] text-[#57534E] mr-2">
            <span className="inline-flex items-center gap-1">
              <span className="w-2 h-2 rounded-sm bg-[#1E3A5F]" />
              Main Claim / Claim
            </span>
            <span className="inline-flex items-center gap-1">
              <span className="w-2 h-2 rounded-sm bg-emerald-700" />
              Evidence
            </span>
            <span className="inline-flex items-center gap-1">
              <span className="w-2 h-2 rounded-sm bg-rose-700" />
              Counterargument
            </span>
            <span className="inline-flex items-center gap-1">
              <span className="w-2 h-2 rounded-sm bg-amber-700" />
              Unsupported
            </span>
          </div>

          <button
            type="button"
            onClick={() => focusMainClaim(0)}
            className="px-2.5 py-1 rounded border border-[#D6CFC2] bg-white hover:bg-[#F3EFE7] text-[#18181B] text-[11px] font-medium inline-flex items-center gap-1 cursor-pointer"
            title="Center on Main Claim"
          >
            <Focus className="w-3 h-3 text-[#1E3A5F]" />
            <span>Main Claim</span>
          </button>

          <button
            type="button"
            onClick={handleFitView}
            className="px-2.5 py-1 rounded border border-[#D6CFC2] bg-white hover:bg-[#F3EFE7] text-[#18181B] text-[11px] font-medium inline-flex items-center gap-1 cursor-pointer"
            title="Fit Entire Graph"
          >
            <Maximize2 className="w-3 h-3 text-[#1E3A5F]" />
            <span>Fit View</span>
          </button>

          <button
            type="button"
            onClick={handleToggleFullscreen}
            className="px-2.5 py-1 rounded border border-[#D6CFC2] bg-white hover:bg-[#F3EFE7] text-[#18181B] text-[11px] font-medium inline-flex items-center gap-1 cursor-pointer"
            title={isFullscreen ? "Exit Full Screen" : "Full Screen"}
          >
            {isFullscreen ? (
              <Minimize2 className="w-3 h-3 text-[#1E3A5F]" />
            ) : (
              <Expand className="w-3 h-3 text-[#1E3A5F]" />
            )}
            <span>{isFullscreen ? "Exit Full Screen" : "Full Screen"}</span>
          </button>
        </div>
      </div>

      {fullscreenError && (
        <div
          role="alert"
          className="px-4 py-2 border-b border-amber-300 bg-amber-50 text-amber-950 text-[11px] flex items-center justify-between gap-2 flex-shrink-0"
        >
          <span>{fullscreenError}</span>
          <button
            type="button"
            onClick={() => setFullscreenError(null)}
            className="text-amber-800 hover:text-amber-950 cursor-pointer"
            aria-label="Dismiss full screen message"
          >
            <X className="w-3.5 h-3.5" />
          </button>
        </div>
      )}

      <div
        className={isFullscreen ? "flex-1 min-h-0 w-full bg-[#FAF8F4]" : "h-[480px] w-full bg-[#FAF8F4]"}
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
          <Background color="#D6CFC2" gap={20} />
          <Controls
            showInteractive={false}
            className="!bg-white !border-[#D6CFC2] !text-[#18181B] [&>button]:!bg-white [&>button]:!border-[#E4DFD5] [&>button]:!text-[#18181B] [&>button:hover]:!bg-[#F3EFE7]"
          />
        </ReactFlow>
      </div>

      <div
        className={`px-4 py-3 border-t border-[#E4DFD5] bg-white text-xs flex-shrink-0 ${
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
                  <span className={`w-1.5 h-1.5 rounded-sm ${selectedStyle.dot}`} />
                  <span>{selectedStyle.label}</span>
                </span>
                <span className="font-mono text-[11px] text-[#57534E]">
                  {selectedNode.id} [{selectedNode.start}:{selectedNode.end}]
                </span>
              </div>
              <button
                type="button"
                onClick={() => onSelectNode(null)}
                className="text-[11px] text-[#57534E] hover:text-[#18181B] inline-flex items-center gap-1 cursor-pointer"
              >
                <X className="w-3 h-3" />
                <span>Clear focus</span>
              </button>
            </div>
            <p className="font-serif text-sm text-[#18181B] leading-relaxed" data-testid="selected-node-exact-text">
              "{exactWording}"
            </p>
          </div>
        ) : (
          <div className="flex items-center space-x-2 text-[#57534E]">
            <MousePointerClick className="w-3.5 h-3.5 text-[#1E3A5F]" />
            <span>
              Click any node to highlight its branch and view its exact wording from the source text.
            </span>
          </div>
        )}
      </div>
    </div>
  );
};
