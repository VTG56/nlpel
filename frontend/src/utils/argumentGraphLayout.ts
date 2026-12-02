import { ArgumentGraph, ArgumentGraphEdge, ArgumentGraphNode } from "../types";

export const CARD_WIDTH = 240;
export const CARD_HEIGHT = 116;
const H_GAP = 64;
const V_PITCH = 220;
const LEAF_SUBROW_PITCH = 172;
const MAX_LEAF_COLUMNS = 2;

export interface LayoutResult {
  positions: Map<string, { x: number; y: number }>;
  edgeHandles: Map<string, { sourceHandle: string; targetHandle: string }>;
  bounds: { minX: number; maxX: number; minY: number; maxY: number };
  mainNodeId: string | null;
}

interface SubtreeBox {
  width: number;
  offsets: Map<string, { x: number; y: number }>;
}

const CLAIM_LIKE_ROLES = new Set(["main_claim", "claim", "unsupported_assertion"]);

function pickPrimaryParent(
  node: ArgumentGraphNode,
  outgoingEdges: ArgumentGraphEdge[],
  nodeMap: Map<string, ArgumentGraphNode>,
  mainNodeId: string
): string | null {
  const candidates = outgoingEdges.filter((e) => e.target !== node.id && nodeMap.has(e.target));
  if (candidates.length === 0) return null;

  // Prefer linking to a non-main claim before main_claim so premises stay with their branch claim
  const nonMainClaimEdge = candidates.find((e) => {
    const target = nodeMap.get(e.target);
    return target && target.id !== mainNodeId && CLAIM_LIKE_ROLES.has(target.role);
  });
  if (nonMainClaimEdge) return nonMainClaimEdge.target;

  const mainEdge = candidates.find((e) => e.target === mainNodeId);
  if (mainEdge) return mainEdge.target;

  return candidates[0].target;
}

function wouldCreateCycle(
  nodeId: string,
  candidateParent: string,
  parentOf: Map<string, string>
): boolean {
  let curr: string | undefined = candidateParent;
  const seen = new Set<string>([nodeId]);
  while (curr) {
    if (seen.has(curr)) return true;
    seen.add(curr);
    curr = parentOf.get(curr);
  }
  return false;
}

export function computeArgumentGraphLayout(graph: ArgumentGraph): LayoutResult {
  const positions = new Map<string, { x: number; y: number }>();
  const edgeHandles = new Map<string, { sourceHandle: string; targetHandle: string }>();
  if (!graph.nodes.length) {
    return {
      positions,
      edgeHandles,
      bounds: { minX: 0, maxX: 0, minY: 0, maxY: 0 },
      mainNodeId: null,
    };
  }

  const nodeMap = new Map<string, ArgumentGraphNode>(graph.nodes.map((n) => [n.id, n]));
  const mainNode =
    graph.nodes.find((n) => n.role === "main_claim") ??
    graph.nodes.find((n) => n.role === "claim") ??
    graph.nodes[0];

  const outgoing = new Map<string, ArgumentGraphEdge[]>();
  for (const edge of graph.edges) {
    const list = outgoing.get(edge.source) ?? [];
    list.push(edge);
    outgoing.set(edge.source, list);
  }

  // Assign each node at most one primary parent (tree edge) for branch grouping
  const parentOf = new Map<string, string>();
  for (const node of graph.nodes) {
    if (node.id === mainNode.id) continue;
    const candidate = pickPrimaryParent(
      node,
      outgoing.get(node.id) ?? [],
      nodeMap,
      mainNode.id
    );
    if (candidate && !wouldCreateCycle(node.id, candidate, parentOf)) {
      parentOf.set(node.id, candidate);
    }
  }

  const childrenOf = new Map<string, ArgumentGraphNode[]>();
  const roots: ArgumentGraphNode[] = [];

  for (const node of graph.nodes) {
    const parentId = parentOf.get(node.id);
    if (parentId && nodeMap.has(parentId)) {
      const list = childrenOf.get(parentId) ?? [];
      list.push(node);
      childrenOf.set(parentId, list);
    } else {
      roots.push(node);
    }
  }

  // Keep mainNode first, then other roots ordered by source text position
  roots.sort((a, b) => {
    if (a.id === mainNode.id) return -1;
    if (b.id === mainNode.id) return 1;
    return a.start - b.start;
  });

  for (const [, list] of childrenOf) {
    list.sort((a, b) => a.start - b.start);
  }

  const wrappedLeafSide = new Map<string, { parentId: string; col: number }>();

  const layoutLeafGrid = (
    parentId: string,
    leafNodes: ArgumentGraphNode[],
    yStart: number
  ): SubtreeBox => {
    const cols = Math.min(MAX_LEAF_COLUMNS, leafNodes.length);
    const gridWidth = cols * CARD_WIDTH + (cols - 1) * H_GAP;
    const offsets = new Map<string, { x: number; y: number }>();

    leafNodes.forEach((leaf, idx) => {
      const col = idx % cols;
      const row = Math.floor(idx / cols);
      offsets.set(leaf.id, {
        x: col * (CARD_WIDTH + H_GAP),
        y: yStart + row * (LEAF_SUBROW_PITCH + 28),
      });
      if (row >= 1) {
        wrappedLeafSide.set(leaf.id, { parentId, col });
      }
    });

    return { width: gridWidth, offsets };
  };

  const layoutSubtree = (nodeId: string, yOffset: number): SubtreeBox => {
    const children = childrenOf.get(nodeId) ?? [];
    const offsets = new Map<string, { x: number; y: number }>();

    if (children.length === 0) {
      offsets.set(nodeId, { x: 0, y: yOffset });
      return { width: CARD_WIDTH, offsets };
    }

    // Wrap leaf-only children beneath a non-main branch claim into a compact 2-column grid
    const allLeaves = children.every((c) => (childrenOf.get(c.id) ?? []).length === 0);
    if (allLeaves && nodeId !== mainNode.id && children.length > MAX_LEAF_COLUMNS) {
      const grid = layoutLeafGrid(nodeId, children, yOffset + V_PITCH);
      const parentX = (grid.width - CARD_WIDTH) / 2;
      offsets.set(nodeId, { x: parentX, y: yOffset });
      for (const [id, pos] of grid.offsets) {
        offsets.set(id, pos);
      }
      return { width: grid.width, offsets };
    }

    // For a crowded main_claim (>4 direct children), pack leaf-only premise and unsupported groups
    // into compact 2-column blocks on the sides of the branch claims so the graph stays compact.
    let childBoxes: { anchorId: string; box: SubtreeBox }[];
    if (nodeId === mainNode.id && children.length > 4) {
      const directPremiseLeaves = children.filter(
        (c) =>
          (childrenOf.get(c.id) ?? []).length === 0 &&
          !CLAIM_LIKE_ROLES.has(c.role)
      );
      const leafAssertions = children.filter(
        (c) =>
          (childrenOf.get(c.id) ?? []).length === 0 &&
          c.role === "unsupported_assertion"
      );
      const branchChildren = children.filter(
        (c) =>
          !directPremiseLeaves.includes(c) && !leafAssertions.includes(c)
      );

      childBoxes = [];
      if (directPremiseLeaves.length >= 2) {
        childBoxes.push({
          anchorId: directPremiseLeaves[0].id,
          box: layoutLeafGrid(nodeId, directPremiseLeaves, yOffset + V_PITCH),
        });
      } else {
        for (const c of directPremiseLeaves) {
          childBoxes.push({ anchorId: c.id, box: layoutSubtree(c.id, yOffset + V_PITCH) });
        }
      }

      for (const c of branchChildren) {
        childBoxes.push({ anchorId: c.id, box: layoutSubtree(c.id, yOffset + V_PITCH) });
      }

      if (leafAssertions.length >= 2) {
        childBoxes.push({
          anchorId: leafAssertions[0].id,
          box: layoutLeafGrid(nodeId, leafAssertions, yOffset + V_PITCH),
        });
      } else {
        for (const c of leafAssertions) {
          childBoxes.push({ anchorId: c.id, box: layoutSubtree(c.id, yOffset + V_PITCH) });
        }
      }
    } else {
      childBoxes = children.map((child) => ({
        anchorId: child.id,
        box: layoutSubtree(child.id, yOffset + V_PITCH),
      }));
    }

    const totalChildrenWidth =
      childBoxes.reduce((sum, item) => sum + item.box.width, 0) +
      Math.max(0, childBoxes.length - 1) * H_GAP;

    const boxWidth = Math.max(CARD_WIDTH, totalChildrenWidth);
    const startX = (boxWidth - totalChildrenWidth) / 2;

    let cursorX = startX;
    let firstChildCenter = 0;
    let lastChildCenter = 0;

    childBoxes.forEach(({ anchorId, box }, idx) => {
      for (const [id, pos] of box.offsets) {
        offsets.set(id, { x: pos.x + cursorX, y: pos.y });
      }
      const anchorPos = box.offsets.get(anchorId)!;
      const center = cursorX + anchorPos.x + CARD_WIDTH / 2;
      if (idx === 0) firstChildCenter = center;
      if (idx === childBoxes.length - 1) lastChildCenter = center;
      cursorX += box.width + H_GAP;
    });

    const parentCenter = (firstChildCenter + lastChildCenter) / 2;
    offsets.set(nodeId, { x: parentCenter - CARD_WIDTH / 2, y: yOffset });

    return { width: boxWidth, offsets };
  };

  // Layout main tree first, then place disconnected/isolated components neatly beside it
  let globalX = 0;
  const mainRoot = roots[0];
  const mainBox = layoutSubtree(mainRoot.id, 0);
  for (const [id, pos] of mainBox.offsets) {
    positions.set(id, pos);
  }
  globalX += mainBox.width + H_GAP * 1.5;

  const extraRoots = roots.slice(1);
  if (extraRoots.length > 0) {
    // Stack isolated singletons in a clean vertical column or small subtrees to the right
    let extraY = 0;
    for (const root of extraRoots) {
      const box = layoutSubtree(root.id, extraY);
      for (const [id, pos] of box.offsets) {
        positions.set(id, { x: pos.x + globalX, y: pos.y });
      }
      let maxSubY = extraY;
      for (const pos of box.offsets.values()) {
        if (pos.y > maxSubY) maxSubY = pos.y;
      }
      extraY = maxSubY + LEAF_SUBROW_PITCH;
    }
  }

  let minX = Infinity;
  let maxX = -Infinity;
  let minY = Infinity;
  let maxY = -Infinity;
  for (const pos of positions.values()) {
    minX = Math.min(minX, pos.x);
    maxX = Math.max(maxX, pos.x + CARD_WIDTH);
    minY = Math.min(minY, pos.y);
    maxY = Math.max(maxY, pos.y + CARD_HEIGHT);
  }

  for (const edge of graph.edges) {
    const wrapped = wrappedLeafSide.get(edge.source);
    if (wrapped && wrapped.parentId === edge.target) {
      edgeHandles.set(
        edge.id,
        wrapped.col === 0
          ? { sourceHandle: "source-left", targetHandle: "target-left" }
          : { sourceHandle: "source-right", targetHandle: "target-right" }
      );
    } else {
      edgeHandles.set(
        edge.id,
        selectEdgeHandles(positions.get(edge.source), positions.get(edge.target))
      );
    }
  }

  return {
    positions,
    edgeHandles,
    bounds: {
      minX: Number.isFinite(minX) ? minX : 0,
      maxX: Number.isFinite(maxX) ? maxX : CARD_WIDTH,
      minY: Number.isFinite(minY) ? minY : 0,
      maxY: Number.isFinite(maxY) ? maxY : CARD_HEIGHT,
    },
    mainNodeId: mainNode.id,
  };
}

export function selectEdgeHandles(
  sourcePos: { x: number; y: number } | undefined,
  targetPos: { x: number; y: number } | undefined
): { sourceHandle: string; targetHandle: string } {
  if (!sourcePos || !targetPos) {
    return { sourceHandle: "source-top", targetHandle: "target-bottom" };
  }

  const dy = sourcePos.y - targetPos.y;
  const dx = sourcePos.x - targetPos.x;

  // Normal hierarchy: source is below target -> arrow points upward into target bottom
  if (dy > 24) {
    return { sourceHandle: "source-top", targetHandle: "target-bottom" };
  }
  // Downward cross-link: source is above target
  if (dy < -24) {
    return { sourceHandle: "source-bottom", targetHandle: "target-top" };
  }
  // Same horizontal tier cross-link
  if (dx < 0) {
    return { sourceHandle: "source-right", targetHandle: "target-left" };
  }
  return { sourceHandle: "source-left", targetHandle: "target-right" };
}
