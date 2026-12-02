"""Pathway data utilities for interpretable multi-omics dependency prediction."""
from __future__ import annotations

from collections import OrderedDict
from pathlib import Path
from typing import Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import networkx as nx
import numpy as np
import pandas as pd
import torch


def _normalise_gene_name(name: str) -> str:
    return str(name).strip().upper()


def load_pathway_gene_map(
    gmt_file: str,
    gene_names: Sequence[str],
    min_genes: int = 5,
    max_genes: Optional[int] = 500,
    species_prefix: str = "R-HSA-",
) -> "OrderedDict[str, List[int]]":
    """Load a GMT file and return an ordered pathway -> expression-column map.

    Supports both standard GMT and Reactome's name/id variant. Gene symbols are
    matched case-insensitively. Very small or very large pathways can be removed,
    which reduces noisy and non-specific pathway representations.
    """
    gene_to_index = {
        _normalise_gene_name(gene): idx for idx, gene in enumerate(gene_names)
    }
    pathway_gene_map: "OrderedDict[str, List[int]]" = OrderedDict()

    with open(gmt_file, "r", encoding="latin-1") as handle:
        for line in handle:
            parts = line.rstrip("\n").split("\t")
            if len(parts) < 3:
                continue

            if parts[0].startswith(species_prefix):
                pathway_id = parts[0]
                pathway_name = parts[1]
            elif len(parts) > 1 and parts[1].startswith(species_prefix):
                pathway_name = parts[0]
                pathway_id = parts[1]
            else:
                pathway_name = parts[0]
                pathway_id = parts[0]

            indices = sorted({
                gene_to_index[_normalise_gene_name(gene)]
                for gene in parts[2:]
                if _normalise_gene_name(gene) in gene_to_index
            })
            if len(indices) < min_genes:
                continue
            if max_genes is not None and len(indices) > max_genes:
                continue

            # Keep pathway id as the stable key; pathway names can be loaded separately.
            pathway_gene_map[pathway_id] = indices

    associations = sum(len(v) for v in pathway_gene_map.values())
    covered_genes = len({g for genes in pathway_gene_map.values() for g in genes})
    print(
        f"Loaded {len(pathway_gene_map)} pathways, "
        f"{associations} gene-pathway associations, {covered_genes} unique genes"
    )
    return pathway_gene_map


def load_pathway_names(gmt_file: str, species_prefix: str = "R-HSA-") -> Dict[str, str]:
    """Return pathway_id -> pathway_name from a GMT file."""
    names: Dict[str, str] = {}
    with open(gmt_file, "r", encoding="latin-1") as handle:
        for line in handle:
            parts = line.rstrip("\n").split("\t")
            if len(parts) < 2:
                continue
            if parts[0].startswith(species_prefix):
                names[parts[0]] = parts[1]
            elif parts[1].startswith(species_prefix):
                names[parts[1]] = parts[0]
    return names


def load_reactome_hierarchy(
    relation_file: str,
    species_prefix: str = "R-HSA",
) -> nx.DiGraph:
    """Load Reactome child-parent relations as a directed graph."""
    graph = nx.DiGraph()
    with open(relation_file, "r", encoding="utf-8") as handle:
        for line in handle:
            parts = line.strip().split("\t")
            if len(parts) < 2:
                continue
            child, parent = parts[:2]
            if child.startswith(species_prefix) and parent.startswith(species_prefix):
                graph.add_edge(child, parent)
    print(
        f"Loaded Reactome hierarchy with {graph.number_of_nodes()} nodes "
        f"and {graph.number_of_edges()} edges"
    )
    return graph


def build_pathway_hierarchy_mask(
    pathway_ids: Sequence[str],
    relation_file: str,
    species_prefix: str = "R-HSA",
    max_hops: Optional[int] = 2,
    include_self: bool = True,
) -> torch.Tensor:
    """Build a Boolean pathway attention mask.

    True means that two pathway tokens are allowed to interact. Pathways are
    connected if their shortest undirected Reactome distance is <= max_hops.
    Set max_hops=None to allow any connected ancestor/descendant relation.
    """
    directed = load_reactome_hierarchy(relation_file, species_prefix)
    graph = directed.to_undirected()
    n = len(pathway_ids)
    mask = torch.zeros((n, n), dtype=torch.bool)

    for i, p1 in enumerate(pathway_ids):
        if include_self:
            mask[i, i] = True
        if p1 not in graph:
            continue
        lengths = nx.single_source_shortest_path_length(
            graph, p1, cutoff=max_hops
        ) if max_hops is not None else nx.single_source_shortest_path_length(graph, p1)
        for j, p2 in enumerate(pathway_ids):
            if p2 in lengths and (max_hops is None or lengths[p2] <= max_hops):
                mask[i, j] = True
    return mask


def get_pathway_attention_bias(
    relation_file: str,
    pathway_ids: Sequence[str],
    species_prefix: str = "R-HSA",
    max_hops: int = 3,
    scale: float = 1.0,
    decay: float = 1.0,
    unrelated_bias: float = -2.0,
) -> torch.Tensor:
    """Create distance-aware additive attention bias.

    Related pathways receive scale * exp(-distance / decay); unrelated pathways
    receive a negative bias. This is materially stronger and more informative
    than assigning all related pairs a fixed 1e-3 value.
    """
    if decay <= 0:
        raise ValueError("decay must be positive")

    directed = load_reactome_hierarchy(relation_file, species_prefix)
    graph = directed.to_undirected()
    n = len(pathway_ids)
    bias = torch.full((n, n), float(unrelated_bias), dtype=torch.float32)

    for i, p1 in enumerate(pathway_ids):
        bias[i, i] = float(scale)
        if p1 not in graph:
            continue
        lengths = nx.single_source_shortest_path_length(graph, p1, cutoff=max_hops)
        for j, p2 in enumerate(pathway_ids):
            distance = lengths.get(p2)
            if distance is not None:
                bias[i, j] = float(scale * np.exp(-distance / decay))
    return bias


def build_gene_pathway_fingerprint(
    dependency_genes: Sequence[str],
    expression_gene_names: Sequence[str],
    pathway_gene_map: Mapping[str, Sequence[int]],
    normalise: bool = True,
) -> Tuple[torch.Tensor, List[str]]:
    """Build a real binary gene-by-pathway fingerprint matrix.

    Rows correspond to dependency target genes and columns correspond to
    pathways. This replaces random gene fingerprints in the original script.
    """
    pathway_ids = list(pathway_gene_map.keys())
    expr_names = [_normalise_gene_name(g) for g in expression_gene_names]
    gene_to_expr_idx = {gene: i for i, gene in enumerate(expr_names)}

    membership = torch.zeros(
        (len(dependency_genes), len(pathway_ids)), dtype=torch.float32
    )
    pathway_sets = [set(pathway_gene_map[pid]) for pid in pathway_ids]

    for row, gene in enumerate(dependency_genes):
        expr_idx = gene_to_expr_idx.get(_normalise_gene_name(gene))
        if expr_idx is None:
            continue
        for col, gene_indices in enumerate(pathway_sets):
            if expr_idx in gene_indices:
                membership[row, col] = 1.0

    if normalise:
        # L2 normalization prevents genes annotated to many pathways dominating.
        membership = torch.nn.functional.normalize(membership, p=2, dim=1)
        membership = torch.nan_to_num(membership)

    covered = int((membership.abs().sum(dim=1) > 0).sum().item())
    print(
        f"Built gene-pathway fingerprints for {covered}/{len(dependency_genes)} target genes "
        f"across {len(pathway_ids)} pathways"
    )
    return membership, pathway_ids


def randomise_pathway_gene_map(
    pathway_gene_map: Mapping[str, Sequence[int]],
    num_genes: int,
    seed: int = 66,
) -> "OrderedDict[str, List[int]]":
    """Generate size-matched random pathways for a negative-control ablation."""
    rng = np.random.default_rng(seed)
    random_map: "OrderedDict[str, List[int]]" = OrderedDict()
    for pathway_id, genes in pathway_gene_map.items():
        size = min(len(genes), num_genes)
        sampled = rng.choice(num_genes, size=size, replace=False)
        random_map[pathway_id] = sorted(sampled.tolist())
    return random_map


def export_pathway_scores(
    scores: torch.Tensor,
    pathway_ids: Sequence[str],
    output_file: str,
    sample_ids: Optional[Sequence[str]] = None,
    pathway_names: Optional[Mapping[str, str]] = None,
) -> pd.DataFrame:
    """Save sample-specific pathway scores or weights as a CSV file."""
    matrix = scores.detach().cpu().numpy()
    columns = [
        pathway_names.get(pid, pid) if pathway_names is not None else pid
        for pid in pathway_ids
    ]
    index = list(sample_ids) if sample_ids is not None else None
    frame = pd.DataFrame(matrix, columns=columns, index=index)
    Path(output_file).parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(output_file)
    return frame
