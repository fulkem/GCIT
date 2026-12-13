from __future__ import annotations
import math
import torch
from torch import nn


class MultiGraphGCIT(nn.Module):
    """Gene-conditioned innovation model with gated multi-view graph context.

    REAL: five biological graphs.
    REWIRED: five degree-preserving rewired graphs.
    NOGRAPH: identical self pathway and normalization, graph residual disabled.

    The graph pathway uses learned neighbor weighting plus relation-specific and
    per-gene master gates. This keeps the model inexpensive while allowing a
    gene to suppress unhelpful network context entirely.
    """

    def __init__(
        self,
        n_genes,
        node_feature_dim=8,
        n_relations=5,
        hidden_dim=64,
        gene_embed_dim=32,
        dropout=0.1,
        variant='real',
        initial_graph_gate_logit=0.0,
    ):
        super().__init__()
        variant = variant.lower()
        if variant not in {'real', 'rewired', 'nograph'}:
            raise ValueError(variant)
        self.variant = variant
        self.n_relations = int(n_relations)
        self.dropout = float(dropout)

        self.gene_embed = nn.Embedding(int(n_genes), int(gene_embed_dim))
        self.self_encoder = nn.Sequential(
            nn.Linear(node_feature_dim + gene_embed_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
        )

        # Per-relation neighbor values and learned source-node importance.
        self.rel_value = nn.ModuleList([
            nn.Linear(hidden_dim, hidden_dim, bias=False)
            for _ in range(n_relations)
        ])
        self.rel_neighbor_weight = nn.ModuleList([
            nn.Sequential(
                nn.Linear(hidden_dim, hidden_dim // 2),
                nn.GELU(),
                nn.Linear(hidden_dim // 2, 1),
            ) for _ in range(n_relations)
        ])

        # Target-gene relation-use gates; unlike v2.0, they are not renormalized
        # by their sum, so all relations can be switched off simultaneously.
        self.rel_use_gate = nn.ModuleList([
            nn.Sequential(
                nn.Linear(2 * hidden_dim, hidden_dim // 2),
                nn.GELU(),
                nn.Linear(hidden_dim // 2, 1),
            ) for _ in range(n_relations)
        ])

        # Per-gene master graph gate plus a conservative global scale.
        self.graph_gate = nn.Sequential(
            nn.Linear(2 * hidden_dim, hidden_dim // 2),
            nn.GELU(),
            nn.Linear(hidden_dim // 2, 1),
        )
        self.graph_scale_logit = nn.Parameter(torch.tensor(float(initial_graph_gate_logit)))

        # Applied to all variants, including NOGRAPH, so REAL-vs-NOGRAPH differs
        # only by the graph residual itself.
        self.post_graph = nn.LayerNorm(hidden_dim)
        self.global_proj = nn.Sequential(nn.Linear(hidden_dim, hidden_dim), nn.GELU())

        dec_in = hidden_dim + hidden_dim + node_feature_dim + gene_embed_dim + 6
        self.shared_decoder = nn.Sequential(
            nn.Linear(dec_in, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.GELU(),
        )
        self.delta_head = nn.Linear(hidden_dim // 2, 1)
        self.innovation_head = nn.Linear(hidden_dim // 2, 1)

    @staticmethod
    def time_features(origin_h, delta_h, n, device, dtype):
        o = float(origin_h) / 72.0
        d = float(delta_h) / 60.0
        v = torch.tensor(
            [
                o,
                d,
                math.sin(math.pi * o),
                math.cos(math.pi * o),
                math.sin(math.pi * d),
                math.cos(math.pi * d),
            ],
            device=device,
            dtype=dtype,
        )
        return v.view(1, -1).expand(n, -1)

    @staticmethod
    def _weighted_mean_aggregate(values, node_weight, edge_index):
        """Neighbor-weighted mean using learned source-node weights.

        node_weight is [N,1] in (0,1). This avoids expensive per-edge attention
        logits while still allowing informative genes to contribute more than
        uninformative neighbors.
        """
        if edge_index is None or edge_index.numel() == 0:
            return torch.zeros_like(values)
        src, dst = edge_index[0], edge_index[1]
        w = node_weight[src]
        agg = torch.zeros_like(values)
        agg.index_add_(0, dst, values[src] * w)
        denom = torch.zeros((values.shape[0], 1), device=values.device, dtype=values.dtype)
        denom.index_add_(0, dst, w)
        return agg / denom.clamp_min(1e-6)

    def forward(self, x, edge_indices, origin_h, delta_h, baseline_abs):
        n = x.shape[0]
        ids = torch.arange(n, device=x.device)
        ge = self.gene_embed(ids)
        self_h = self.self_encoder(torch.cat([x, ge], dim=1))

        relation_use = []
        relation_neighbor_weights = []
        graph_gate = torch.zeros((n, 1), device=x.device, dtype=x.dtype)
        fused = torch.zeros_like(self_h)

        if self.variant != 'nograph':
            if len(edge_indices) != self.n_relations:
                raise ValueError('wrong number of relation graphs')

            contrib = []
            for r, e in enumerate(edge_indices):
                value = self.rel_value[r](self_h)
                nw = torch.sigmoid(self.rel_neighbor_weight[r](self_h))
                msg = self._weighted_mean_aggregate(value, nw, e)
                use = torch.sigmoid(self.rel_use_gate[r](torch.cat([self_h, msg], dim=1)))
                contrib.append(use * msg)
                relation_use.append(use)
                relation_neighbor_weights.append(nw)

            # Divide by number of declared relations, not gate sum. Therefore
            # if all relation-use gates approach zero, fused context approaches zero.
            fused = torch.stack(contrib, dim=0).sum(dim=0) / float(self.n_relations)
            graph_gate = torch.sigmoid(self.graph_gate(torch.cat([self_h, fused], dim=1)))
            scale = torch.sigmoid(self.graph_scale_logit)
            h = self.post_graph(self_h + scale * graph_gate * fused)
        else:
            scale = torch.sigmoid(self.graph_scale_logit)
            h = self.post_graph(self_h)

        global_ctx = self.global_proj(self_h.mean(dim=0, keepdim=True)).expand(n, -1)
        t = self.time_features(origin_h, delta_h, n, x.device, x.dtype)
        d = self.shared_decoder(torch.cat([h, global_ctx, x, ge, t], dim=1))

        delta = self.delta_head(d).squeeze(1)
        innov = self.innovation_head(d).squeeze(1)
        abs_score = baseline_abs + innov  # unclamped score used for ranking/evaluation
        abs_hat = torch.clamp(abs_score, min=0.0)  # physical magnitude for reconstruction

        return {
            'delta_z': delta,
            'innovation': innov,
            'abs_score': abs_score,
            'abs_hat': abs_hat,
            'graph_scale': scale,
            'graph_gate': graph_gate,
            'relation_use_gates': relation_use,
            'relation_neighbor_weights': relation_neighbor_weights,
        }
