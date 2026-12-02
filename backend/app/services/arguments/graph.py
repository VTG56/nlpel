"""Phase 6 Argument Graph builder using NetworkX."""

from typing import List
import networkx as nx

from app.schemas import (
    ArgumentComponent,
    ArgumentGraph,
    ArgumentGraphEdge,
    ArgumentGraphNode,
    ArgumentRelation,
)


def build_argument_graph(
    components: List[ArgumentComponent],
    relations: List[ArgumentRelation],
) -> ArgumentGraph:
    """Build a directed NetworkX graph from extracted argument components and relations."""
    graph = nx.DiGraph()

    for comp in components:
        graph.add_node(
            comp.id,
            role=comp.role,
            text=comp.text,
            start=comp.start,
            end=comp.end,
            confidence=comp.confidence,
            is_supported=comp.is_supported,
            has_concrete_evidence=comp.has_concrete_evidence,
            evidence_note=comp.evidence_note,
        )

    for idx, rel in enumerate(relations):
        if rel.source_id in graph and rel.target_id in graph:
            graph.add_edge(
                rel.source_id,
                rel.target_id,
                edge_id=f"edge_{idx}_{rel.source_id}_to_{rel.target_id}",
                relation=rel.relation,
                confidence=rel.confidence,
            )

    nodes: List[ArgumentGraphNode] = [
        ArgumentGraphNode(
            id=str(node_id),
            role=attrs["role"],
            text=attrs["text"],
            start=attrs["start"],
            end=attrs["end"],
            confidence=attrs["confidence"],
            is_supported=attrs.get("is_supported"),
            has_concrete_evidence=attrs.get("has_concrete_evidence"),
            evidence_note=attrs.get("evidence_note"),
            in_degree=int(graph.in_degree(node_id)),
            out_degree=int(graph.out_degree(node_id)),
        )
        for node_id, attrs in graph.nodes(data=True)
    ]

    edges: List[ArgumentGraphEdge] = [
        ArgumentGraphEdge(
            id=attrs["edge_id"],
            source=str(source_id),
            target=str(target_id),
            relation=attrs["relation"],
            confidence=attrs["confidence"],
        )
        for source_id, target_id, attrs in graph.edges(data=True)
    ]

    return ArgumentGraph(nodes=nodes, edges=edges)
