"""Modern PyTorch / PyG inductive MixHop & N-GCN engine for 2026's relational memory.

Adapts the core algorithms from benedekrozemberczki/MixHop-and-N-GCN:
  1. Multi-scale neighborhood propagation (N-GCN) across hop powers [0, 1, 2].
  2. Two-stage MixHop architecture using PyG ``MixHopConv`` layers so delta
     (difference) operators and cross-hop combinations can be learned.
  3. Column-wise L2,1 group-lasso regularization (``group_lasso_loss``) and
     architecture hop-budget profiling (``hop_importance_profile``).
  4. Adapted for **inductive inference**: fixed-dimension hashed n-gram +
     structural feature encoding lets unseen nodes/queries be embedded and
     scored on dynamic memory graphs without fixed vocabulary tables.
"""

from __future__ import annotations

import hashlib
import logging
import math
import os
import re
from dataclasses import dataclass
from typing import Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.data import Data
from torch_geometric.nn import MessagePassing, MixHopConv
from torch_geometric.utils import add_self_loops, degree

logger = logging.getLogger("2026.memory.gnn")

NODE_TYPES = (
    "fact",
    "entity",
    "session",
    "topic",
    "preference",
    "procedure",
    "failure",
    "query",
)
NODE_TYPE_INDEX = {name: idx for idx, name in enumerate(NODE_TYPES)}

TEXT_HASH_DIM = 96
TYPE_DIM = len(NODE_TYPES)
META_DIM = 8
FEATURE_DIM = TEXT_HASH_DIM + TYPE_DIM + META_DIM  # 112 fixed inductive dims

_TOKEN_RE = re.compile(r"[a-z0-9\u0900-\u097f]+", re.IGNORECASE)


def encode_text_vector(text: str, dim: int = TEXT_HASH_DIM) -> torch.Tensor:
    """Inductively hash word and character 3-gram tokens into a fixed vector."""
    vec = torch.zeros(dim, dtype=torch.float32)
    cleaned = (text or "").strip().lower()
    if not cleaned:
        return vec

    tokens = _TOKEN_RE.findall(cleaned)
    features: list[str] = list(tokens)
    for tok in tokens:
        if len(tok) >= 3:
            for i in range(len(tok) - 2):
                features.append(f"c:{tok[i : i + 3]}")
    for i in range(len(tokens) - 1):
        features.append(f"b:{tokens[i]}_{tokens[i + 1]}")

    for feat in features:
        digest = hashlib.blake2b(feat.encode("utf-8"), digest_size=8).digest()
        idx = int.from_bytes(digest[:4], "little") % dim
        sign = 1.0 if (digest[4] & 1) == 0 else -1.0
        vec[idx] += sign

    norm = torch.linalg.vector_norm(vec)
    if norm > 0:
        vec = vec / norm
    return vec


def encode_node_features(
    label: str,
    node_type: str,
    *,
    importance: float = 5.0,
    recency: float = 1.0,
    degree_hint: float = 0.0,
    is_query: bool = False,
) -> torch.Tensor:
    """Build a fixed-size inductive feature vector for any graph memory node."""
    text_vec = encode_text_vector(label, TEXT_HASH_DIM)

    type_vec = torch.zeros(TYPE_DIM, dtype=torch.float32)
    type_idx = NODE_TYPE_INDEX.get(node_type, 0)
    type_vec[type_idx] = 1.0

    imp_norm = max(0.0, min(1.0, float(importance) / 10.0))
    rec_norm = max(0.0, min(1.0, float(recency)))
    deg_norm = min(1.0, math.log1p(max(0.0, float(degree_hint))) / 4.0)
    len_norm = min(1.0, len(label or "") / 160.0)
    meta_vec = torch.tensor(
        [
            imp_norm,
            rec_norm,
            deg_norm,
            len_norm,
            1.0 if is_query else 0.0,
            1.0 if node_type in ("fact", "preference") else 0.0,
            1.0 if node_type in ("entity", "topic") else 0.0,
            1.0,
        ],
        dtype=torch.float32,
    )
    return torch.cat([text_vec, type_vec, meta_vec], dim=0)


class NGCNScaleLayer(MessagePassing):
    """PyG MessagePassing layer computing k-step normalized adjacency propagation.

    Replaces legacy ``SparseNGCNLayer`` from MixHop-and-N-GCN with PyG's
    inductive ``MessagePassing`` using symmetric normalization
    ``D^{-1/2} (A + I) D^{-1/2}``.
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        iterations: int = 1,
        dropout: float = 0.2,
    ) -> None:
        super().__init__(aggr="add")
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.iterations = max(1, iterations)
        self.dropout = dropout
        self.lin = nn.Linear(in_channels, out_channels)
        self.reset_parameters()

    def reset_parameters(self) -> None:
        nn.init.xavier_uniform_(self.lin.weight)
        if self.lin.bias is not None:
            nn.init.zeros_(self.lin.bias)

    def forward(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        edge_weight: torch.Tensor | None = None,
    ) -> torch.Tensor:
        h = self.lin(x)
        h = F.dropout(h, p=self.dropout, training=self.training)
        h = F.relu(h)

        if self.iterations == 1 or edge_index.numel() == 0:
            return h

        num_nodes = x.size(0)
        loop_index, loop_weight = add_self_loops(
            edge_index, edge_attr=edge_weight, fill_value=1.0, num_nodes=num_nodes
        )
        row, col = loop_index
        if loop_weight is None:
            loop_weight = torch.ones(row.size(0), dtype=h.dtype, device=h.device)
        deg = torch.zeros(num_nodes, dtype=h.dtype, device=h.device).scatter_add_(
            0, row, loop_weight
        )
        deg_inv_sqrt = deg.pow(-0.5)
        deg_inv_sqrt.masked_fill_(torch.isinf(deg_inv_sqrt), 0.0)
        norm = deg_inv_sqrt[row] * loop_weight * deg_inv_sqrt[col]

        for _ in range(self.iterations - 1):
            h = self.propagate(loop_index, x=h, norm=norm)
        return h

    def message(self, x_j: torch.Tensor, norm: torch.Tensor) -> torch.Tensor:
        return norm.view(-1, 1) * x_j


class InductiveMixHopNGCN(nn.Module):
    """Inductive hybrid MixHop + N-GCN architecture built on modern PyG.

    Stage 1 combines PyG ``MixHopConv`` (multi-power adjacency mixing across
    hops ``[0, 1, 2]``) with multi-scale ``NGCNScaleLayer`` branches.
    Stage 2 mixes those representations through a second ``MixHopConv`` block so
    higher-order cross-hop and delta patterns are captured inductively.
    """

    def __init__(
        self,
        in_channels: int = FEATURE_DIM,
        hop_hidden: int = 32,
        ngcn_hidden: int = 16,
        powers: Sequence[int] = (0, 1, 2),
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        self.powers = list(powers)
        self.dropout = dropout

        # Stage 1: MixHop multi-power mixing + N-GCN scale branches
        self.mixhop_1 = MixHopConv(
            in_channels=in_channels,
            out_channels=hop_hidden,
            powers=self.powers,
            add_self_loops=True,
        )
        self.ngcn_branches = nn.ModuleList(
            [
                NGCNScaleLayer(
                    in_channels=in_channels,
                    out_channels=ngcn_hidden,
                    iterations=order,
                    dropout=dropout,
                )
                for order in range(1, len(self.powers) + 1)
            ]
        )
        stage1_dim = hop_hidden * len(self.powers) + ngcn_hidden * len(self.powers)
        self.norm_1 = nn.LayerNorm(stage1_dim)

        # Stage 2: Second-order MixHop layer learning cross-hop & delta patterns
        self.mixhop_2 = MixHopConv(
            in_channels=stage1_dim,
            out_channels=hop_hidden,
            powers=self.powers,
            add_self_loops=True,
        )
        self.embed_dim = hop_hidden * len(self.powers)
        self.norm_2 = nn.LayerNorm(self.embed_dim)

        # Relevance & link prediction head (query-conditioned inductive scoring)
        self.query_proj = nn.Linear(in_channels, self.embed_dim)
        self.pair_head = nn.Sequential(
            nn.Linear(self.embed_dim * 2 + 1, 48),
            nn.ReLU(),
            nn.Linear(48, 1),
        )

    def encode(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        edge_weight: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Compute L2-normalized multi-hop embeddings for every node in ``x``."""
        if x.size(0) == 0:
            return torch.zeros((0, self.embed_dim), dtype=torch.float32)

        if edge_index.numel() == 0:
            # Self-loops only when graph has no edges yet
            idx = torch.arange(x.size(0), dtype=torch.long, device=x.device)
            edge_index = torch.stack([idx, idx], dim=0)
            edge_weight = torch.ones(x.size(0), dtype=torch.float32, device=x.device)

        h_mix1 = self.mixhop_1(x, edge_index, edge_weight=edge_weight)
        h_ngcn = [branch(x, edge_index, edge_weight=edge_weight) for branch in self.ngcn_branches]
        h1 = torch.cat([h_mix1, *h_ngcn], dim=-1)
        h1 = F.relu(self.norm_1(h1))
        h1 = F.dropout(h1, p=self.dropout, training=self.training)

        h2 = self.mixhop_2(h1, edge_index, edge_weight=edge_weight)
        h2 = F.relu(self.norm_2(h2))
        return F.normalize(h2, p=2, dim=-1)

    def score_against_query(
        self,
        query_embed: torch.Tensor,
        node_embeds: torch.Tensor,
    ) -> torch.Tensor:
        """Score every node in ``[0, 1]`` relative to a query embedding."""
        if node_embeds.size(0) == 0:
            return torch.zeros(0, dtype=torch.float32)
        q = query_embed.unsqueeze(0).expand_as(node_embeds)
        cos = (q * node_embeds).sum(dim=-1, keepdim=True)
        pair = torch.cat([q, node_embeds, cos], dim=-1)
        logits = self.pair_head(pair).squeeze(-1) + 2.0 * cos.squeeze(-1)
        return torch.sigmoid(logits)

    def group_lasso_loss(self, lambd: float = 0.0005) -> torch.Tensor:
        """Column-wise L2,1 group-lasso regularization from MixHop-and-N-GCN."""
        reg = torch.tensor(0.0, dtype=torch.float32)
        for lin in self.mixhop_1.lins:
            if not isinstance(lin, nn.Identity) and hasattr(lin, "weight"):
                reg = reg + torch.sum(torch.norm(lin.weight, dim=0))
        for lin in self.mixhop_2.lins:
            if not isinstance(lin, nn.Identity) and hasattr(lin, "weight"):
                reg = reg + torch.sum(torch.norm(lin.weight, dim=0))
        for branch in self.ngcn_branches:
            reg = reg + torch.sum(torch.norm(branch.lin.weight, dim=0))
        return lambd * reg

    def hop_importance_profile(self, cut_off: float = 0.05) -> dict[str, float]:
        """Inspect surviving filter weight mass across 0-hop, 1-hop, and 2-hop."""
        profile: dict[str, float] = {}
        for p, lin in zip(self.powers, self.mixhop_2.lins):
            if hasattr(lin, "weight"):
                norms = torch.norm(lin.weight, dim=0)
                active = float((norms >= cut_off).float().mean().item())
                profile[f"hop_{p}"] = round(active, 3)
            else:
                profile[f"hop_{p}"] = 0.0
        return profile


@dataclass
class GraphRankResult:
    """Output of inductive MixHop + N-GCN retrieval over the SQLite memory graph."""

    node_scores: dict[str, float]
    hop_distances: dict[str, int]
    hop_profile: dict[str, float]
    node_count: int
    edge_count: int


class RelationalGraphEngine:
    """Manages the inductive PyG MixHop+N-GCN model, training, and persistence."""

    def __init__(self, weights_path: str | None = None) -> None:
        self.weights_path = weights_path
        torch.manual_seed(42)
        self.model = InductiveMixHopNGCN()
        self._load_weights()

    def _load_weights(self) -> None:
        if not self.weights_path or not os.path.isfile(self.weights_path):
            return
        try:
            state = torch.load(self.weights_path, map_location="cpu", weights_only=True)
            self.model.load_state_dict(state)
            logger.debug("Loaded MixHop weights from %s", self.weights_path)
        except Exception as e:
            logger.warning("Could not load MixHop weights (%s) — using fresh model", e)

    def save_weights(self) -> None:
        if not self.weights_path:
            return
        try:
            os.makedirs(os.path.dirname(os.path.abspath(self.weights_path)), exist_ok=True)
            torch.save(self.model.state_dict(), self.weights_path)
        except Exception as e:
            logger.warning("Could not save MixHop weights: %s", e)

    def build_pyg_data(
        self,
        nodes: list[dict],
        edges: list[dict],
        query_text: str = "",
    ) -> tuple[Data, list[str], dict[str, int]]:
        """Build an inductive PyG ``Data`` object with an optional transient query node."""
        node_ids = [n["node_id"] for n in nodes]
        id_to_idx = {nid: i for i, nid in enumerate(node_ids)}

        degree_counts: dict[str, int] = {}
        src_list: list[int] = []
        dst_list: list[int] = []
        weight_list: list[float] = []

        for e in edges:
            s_id, d_id = e["src_node"], e["dst_node"]
            if s_id not in id_to_idx or d_id not in id_to_idx:
                continue
            si, di = id_to_idx[s_id], id_to_idx[d_id]
            w = max(0.1, float(e.get("weight", 1.0)))
            # Undirected message passing across both directions
            src_list.extend([si, di])
            dst_list.extend([di, si])
            weight_list.extend([w, w])
            degree_counts[s_id] = degree_counts.get(s_id, 0) + 1
            degree_counts[d_id] = degree_counts.get(d_id, 0) + 1

        feat_rows = [
            encode_node_features(
                n["label"],
                n["node_type"],
                importance=float(n.get("importance", 5.0)),
                recency=float(n.get("recency", 1.0)),
                degree_hint=float(degree_counts.get(n["node_id"], 0)),
            )
            for n in nodes
        ]

        # Inductive query node injection: connect live query to lexical/entity anchors
        if query_text.strip() and nodes:
            q_idx = len(feat_rows)
            q_vec = encode_text_vector(query_text)
            feat_rows.append(
                encode_node_features(
                    query_text,
                    "query",
                    importance=10.0,
                    recency=1.0,
                    degree_hint=1.0,
                    is_query=True,
                )
            )
            node_ids.append("__live_query__")

            # Connect query to top matching nodes by inductive text similarity
            sims: list[tuple[float, int]] = []
            for idx, n in enumerate(nodes):
                n_vec = encode_text_vector(n["label"])
                sim = float((q_vec * n_vec).sum().item())
                if sim > 0.20:
                    sims.append((sim, idx))
            if not sims:
                for idx, n in enumerate(nodes):
                    n_vec = encode_text_vector(n["label"])
                    sim = float((q_vec * n_vec).sum().item())
                    if sim > 0.12:
                        sims.append((sim, idx))
            sims.sort(reverse=True)
            for sim, target_idx in sims[:8]:
                w = max(0.25, min(1.0, sim * 1.5))
                src_list.extend([q_idx, target_idx])
                dst_list.extend([target_idx, q_idx])
                weight_list.extend([w, w])

        x = (
            torch.stack(feat_rows, dim=0)
            if feat_rows
            else torch.zeros((0, FEATURE_DIM), dtype=torch.float32)
        )
        if src_list:
            edge_index = torch.tensor([src_list, dst_list], dtype=torch.long)
            edge_weight = torch.tensor(weight_list, dtype=torch.float32)
        else:
            edge_index = torch.zeros((2, 0), dtype=torch.long)
            edge_weight = torch.zeros(0, dtype=torch.float32)

        return Data(x=x, edge_index=edge_index, edge_weight=edge_weight), node_ids, id_to_idx

    @staticmethod
    def _bfs_hop_distances(
        num_nodes: int, edge_index: torch.Tensor, start_idx: int, max_hops: int = 3
    ) -> dict[int, int]:
        adj: dict[int, list[int]] = {}
        if edge_index.numel() > 0:
            srcs = edge_index[0].tolist()
            dsts = edge_index[1].tolist()
            for s, d in zip(srcs, dsts):
                adj.setdefault(s, []).append(d)

        dist: dict[int, int] = {start_idx: 0}
        queue = [start_idx]
        while queue:
            cur = queue.pop(0)
            if dist[cur] >= max_hops:
                continue
            for nxt in adj.get(cur, ()):
                if nxt not in dist:
                    dist[nxt] = dist[cur] + 1
                    queue.append(nxt)
        return dist

    @torch.no_grad()
    def rank_nodes(
        self,
        nodes: list[dict],
        edges: list[dict],
        query_text: str = "",
    ) -> GraphRankResult:
        """Run inductive MixHop+N-GCN inference to score memory graph nodes."""
        if not nodes:
            return GraphRankResult(
                node_scores={},
                hop_distances={},
                hop_profile=self.model.hop_importance_profile(),
                node_count=0,
                edge_count=0,
            )

        self.model.eval()
        data, node_ids, _ = self.build_pyg_data(nodes, edges, query_text=query_text)
        embeds = self.model.encode(data.x, data.edge_index, data.edge_weight)

        if query_text.strip() and node_ids[-1] == "__live_query__":
            query_idx = len(node_ids) - 1
            query_embed = embeds[query_idx]
            target_embeds = embeds[:-1]
            target_ids = node_ids[:-1]
            raw_dists = self._bfs_hop_distances(data.x.size(0), data.edge_index, query_idx)
            hop_distances = {
                node_ids[idx]: hop
                for idx, hop in raw_dists.items()
                if idx < len(target_ids)
            }
        else:
            q_feat = encode_node_features(query_text or "recent memory context", "query", is_query=True)
            query_embed = F.normalize(self.model.query_proj(q_feat), p=2, dim=-1)
            target_embeds = embeds
            target_ids = node_ids
            hop_distances = {}

        scores_tensor = self.model.score_against_query(query_embed, target_embeds)
        node_scores = {
            nid: round(float(score), 4)
            for nid, score in zip(target_ids, scores_tensor.tolist())
        }

        return GraphRankResult(
            node_scores=node_scores,
            hop_distances=hop_distances,
            hop_profile=self.model.hop_importance_profile(),
            node_count=len(nodes),
            edge_count=len(edges),
        )

    def fit_incremental(
        self,
        nodes: list[dict],
        edges: list[dict],
        anchor_node_ids: Sequence[str],
        *,
        epochs: int = 8,
        lr: float = 0.01,
        lambd: float = 0.0005,
    ) -> float:
        """Inductive self-supervised fine-tuning step on recent session subgraphs.

        Pulls connected nodes in the current session's 1-2 hop neighborhood
        closer to the session/anchor embedding while pushing disconnected nodes
        apart, regularized with MixHop's group-lasso penalty.
        """
        if len(nodes) < 3 or not edges or not anchor_node_ids:
            return 0.0

        data, node_ids, id_to_idx = self.build_pyg_data(nodes, edges, query_text="")
        pos_indices = [id_to_idx[nid] for nid in anchor_node_ids if nid in id_to_idx]
        if not pos_indices:
            return 0.0

        pos_set = set(pos_indices)
        neg_indices = [i for i in range(len(node_ids)) if i not in pos_set]
        if not neg_indices:
            return 0.0

        self.model.train()
        optimizer = torch.optim.Adam(self.model.parameters(), lr=lr, weight_decay=1e-4)
        final_loss = 0.0

        for _ in range(max(1, epochs)):
            optimizer.zero_grad()
            embeds = self.model.encode(data.x, data.edge_index, data.edge_weight)
            anchor_embed = F.normalize(embeds[pos_indices].mean(dim=0), p=2, dim=-1)
            scores = self.model.score_against_query(anchor_embed, embeds)

            sample_pos = torch.tensor(pos_indices, dtype=torch.long)
            sample_neg = torch.tensor(neg_indices[: len(pos_indices) * 2], dtype=torch.long)
            pos_loss = F.binary_cross_entropy(
                scores[sample_pos].clamp(1e-5, 1.0 - 1e-5),
                torch.ones(sample_pos.size(0)),
            )
            neg_loss = F.binary_cross_entropy(
                scores[sample_neg].clamp(1e-5, 1.0 - 1e-5),
                torch.zeros(sample_neg.size(0)),
            )
            loss = pos_loss + neg_loss + self.model.group_lasso_loss(lambd=lambd)
            loss.backward()
            optimizer.step()
            final_loss = float(loss.item())

        self.model.eval()
        self.save_weights()
        return round(final_loss, 4)
