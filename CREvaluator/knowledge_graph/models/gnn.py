"""Graph neural network encoders for knowledge-graph link prediction (pure PyTorch).

An encoder computes entity representations by message passing over the
training graph; a KGE decoder (DistMult by default) then scores triples, as in
R-GCN (Schlichtkrull et al., 2018). Available encoders:

* :class:`GCNLayer`: graph convolution with symmetric normalisation (Kipf and
  Welling, 2017); ignores relation types.
* :class:`RGCNLayer`: relation-specific weights with basis decomposition
  (Schlichtkrull et al., 2018).
* :class:`GATLayer`: multi-head graph attention (Velickovic et al., 2018), with
  optional relation-aware attention.

Every relation ``r`` also gets an inverse relation ``r + R`` so messages flow
both ways, and every node has a self-loop. Message passing runs over the full
graph, which suits small and medium knowledge graphs.
"""

from __future__ import annotations

from .embeddings import KGEModel, nn, torch


def _add_self_loops(edge_index: torch.Tensor, num_nodes: int) -> torch.Tensor:
    loops = torch.arange(num_nodes, device=edge_index.device)
    return torch.cat([edge_index, torch.stack([loops, loops])], dim=1)


class GCNLayer(nn.Module):
    """Graph convolution: ``h_i' = sum_j (deg_i deg_j)^-1/2 W h_j`` over neighbours and self."""

    def __init__(self, in_dim: int, out_dim: int) -> None:
        super().__init__()
        self.linear = nn.Linear(in_dim, out_dim)

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor, edge_type: torch.Tensor | None = None) -> torch.Tensor:
        n = x.size(0)
        src, dst = _add_self_loops(edge_index, n)
        degree = torch.zeros(n, device=x.device, dtype=x.dtype).index_add_(
            0, dst, torch.ones(dst.size(0), device=x.device, dtype=x.dtype))
        norm = degree[src].rsqrt() * degree[dst].rsqrt()
        h = self.linear(x)
        return torch.zeros_like(h).index_add_(0, dst, h[src] * norm.unsqueeze(-1))


class RGCNLayer(nn.Module):
    """Relational graph convolution with basis decomposition.

    ``h_i' = W_0 h_i + sum_r sum_{j in N_r(i)} (1 / |N_r(i)|) W_r h_j`` with
    ``W_r = sum_b a_rb V_b``.
    """

    def __init__(self, in_dim: int, out_dim: int, num_relations: int, num_bases: int = 4) -> None:
        super().__init__()
        self.num_relations = num_relations
        self.bases = nn.Parameter(torch.empty(num_bases, in_dim, out_dim))
        self.coefficients = nn.Parameter(torch.empty(num_relations, num_bases))
        self.self_loop = nn.Linear(in_dim, out_dim)
        nn.init.xavier_uniform_(self.bases)
        nn.init.xavier_uniform_(self.coefficients)

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor, edge_type: torch.Tensor) -> torch.Tensor:
        src, dst = edge_index
        projected = torch.einsum("ni,bio->bno", x, self.bases)           # (bases, nodes, out)
        coef = self.coefficients[edge_type]                               # (edges, bases)
        messages = torch.einsum("eb,ebo->eo", coef, projected[:, src].transpose(0, 1))
        # normalise by the number of incoming edges of the same relation
        key = dst * self.num_relations + edge_type
        counts = torch.zeros(x.size(0) * self.num_relations, device=x.device, dtype=x.dtype).index_add_(
            0, key, torch.ones(key.size(0), device=x.device, dtype=x.dtype))
        messages = messages / counts[key].unsqueeze(-1)
        return self.self_loop(x).index_add_(0, dst, messages)


class GATLayer(nn.Module):
    """Multi-head graph attention.

    Attention logits are ``LeakyReLU(a_src.Wh_j + a_dst.Wh_i [+ a_rel(r)])``,
    normalised over each node's incoming edges (including a self-loop).
    With ``num_relations`` set, a learned per-relation, per-head term enters
    the attention, making it relation-aware.
    """

    def __init__(self, in_dim: int, out_dim: int, heads: int = 4, *, concat: bool = True,
                 num_relations: int | None = None, dropout: float = 0.0, negative_slope: float = 0.2) -> None:
        super().__init__()
        self.heads, self.out_dim, self.concat = heads, out_dim, concat
        self.linear = nn.Linear(in_dim, heads * out_dim, bias=False)
        self.att_src = nn.Parameter(torch.empty(heads, out_dim))
        self.att_dst = nn.Parameter(torch.empty(heads, out_dim))
        # one extra slot for self-loops
        self.relation = nn.Embedding(num_relations + 1, heads) if num_relations else None
        if self.relation is not None:
            nn.init.zeros_(self.relation.weight)
        self.leaky_relu = nn.LeakyReLU(negative_slope)
        self.dropout = nn.Dropout(dropout)
        self.bias = nn.Parameter(torch.zeros(heads * out_dim if concat else out_dim))
        nn.init.xavier_uniform_(self.att_src)
        nn.init.xavier_uniform_(self.att_dst)
        self.attention_weights: torch.Tensor | None = None  # last attention (edges incl. self-loops, heads)

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor, edge_type: torch.Tensor | None = None) -> torch.Tensor:
        n = x.size(0)
        src, dst = _add_self_loops(edge_index, n)
        h = self.linear(x).view(n, self.heads, self.out_dim)
        logits = (h[src] * self.att_src).sum(-1) + (h[dst] * self.att_dst).sum(-1)    # (edges, heads)
        if self.relation is not None and edge_type is not None:
            self_type = torch.full((n,), self.relation.num_embeddings - 1, device=x.device, dtype=edge_type.dtype)
            logits = logits + self.relation(torch.cat([edge_type, self_type]))
        logits = self.leaky_relu(logits)
        # softmax over the incoming edges of each destination node
        index = dst.unsqueeze(-1).expand_as(logits)
        maximum = torch.full((n, self.heads), float("-inf"), device=x.device, dtype=logits.dtype).scatter_reduce(
            0, index, logits.detach(), reduce="amax", include_self=True)
        weights = torch.exp(logits - maximum[dst])
        total = torch.zeros(n, self.heads, device=x.device, dtype=weights.dtype).index_add_(0, dst, weights)
        alpha = weights / total[dst].clamp(min=1e-16)
        self.attention_weights = alpha.detach()
        alpha = self.dropout(alpha)
        out = torch.zeros(n, self.heads, self.out_dim, device=x.device, dtype=h.dtype).index_add_(
            0, dst, h[src] * alpha.unsqueeze(-1))
        out = out.reshape(n, -1) if self.concat else out.mean(dim=1)
        return out + self.bias


ENCODERS = ("gcn", "rgcn", "gat")


class GNNLinkPredictor(KGEModel):
    """GNN encoder over the training graph plus a KGE decoder.

    Call :meth:`set_graph` with the training triples (as an id tensor) before
    scoring; :func:`~CREvaluator.knowledge_graph.models.train_link_predictor`
    does this automatically.
    """

    def __init__(self, num_entities: int, num_relations: int, dim: int = 64, *, encoder: str = "gat",
                 num_layers: int = 2, heads: int = 4, num_bases: int = 4, decoder: str = "distmult",
                 dropout: float = 0.1) -> None:
        super().__init__(num_entities, num_relations, dim, decoder=decoder)
        if encoder not in ENCODERS:
            raise ValueError(f"encoder must be one of {ENCODERS}")
        if encoder == "gat" and dim % heads:
            raise ValueError("dim must be divisible by heads for GAT")
        self.encoder_name = encoder
        edge_relations = 2 * num_relations  # relations plus their inverses
        layers = []
        for _ in range(num_layers):
            if encoder == "gcn":
                layers.append(GCNLayer(dim, dim))
            elif encoder == "rgcn":
                layers.append(RGCNLayer(dim, dim, edge_relations, num_bases))
            else:
                layers.append(GATLayer(dim, dim // heads, heads, num_relations=edge_relations, dropout=dropout))
        self.layers = nn.ModuleList(layers)
        self.activation = nn.ReLU()
        self.dropout = nn.Dropout(dropout)
        self.register_buffer("edge_index", torch.empty(2, 0, dtype=torch.long), persistent=False)
        self.register_buffer("edge_type", torch.empty(0, dtype=torch.long), persistent=False)

    @property
    def has_graph(self) -> bool:
        return self.edge_index.numel() > 0

    def set_graph(self, triples: torch.Tensor) -> None:
        """Use ``(n, 3)`` id triples as the message-passing graph (inverse edges added)."""
        triples = torch.as_tensor(triples, dtype=torch.long, device=self.entity.weight.device)
        heads, relations, tails = triples.unbind(-1)
        self.edge_index = torch.cat([torch.stack([heads, tails]), torch.stack([tails, heads])], dim=1)
        self.edge_type = torch.cat([relations, relations + self.num_relations])

    def entity_representations(self) -> torch.Tensor:
        if not self.has_graph:
            raise RuntimeError("Call set_graph(train_triples) before using a GNN model")
        x = self.entity.weight
        for index, layer in enumerate(self.layers):
            h = layer(self.dropout(x), self.edge_index, self.edge_type)
            x = h if index == len(self.layers) - 1 else self.activation(h)
        return x


class GCN(GNNLinkPredictor):
    """GCN encoder + KGE decoder."""

    def __init__(self, num_entities: int, num_relations: int, dim: int = 64, **kwargs) -> None:
        super().__init__(num_entities, num_relations, dim, encoder="gcn", **kwargs)


class RGCN(GNNLinkPredictor):
    """R-GCN encoder (relation-specific weights) + KGE decoder."""

    def __init__(self, num_entities: int, num_relations: int, dim: int = 64, **kwargs) -> None:
        super().__init__(num_entities, num_relations, dim, encoder="rgcn", **kwargs)


class GAT(GNNLinkPredictor):
    """Relation-aware graph attention encoder + KGE decoder."""

    def __init__(self, num_entities: int, num_relations: int, dim: int = 64, **kwargs) -> None:
        super().__init__(num_entities, num_relations, dim, encoder="gat", **kwargs)


__all__ = ["ENCODERS", "GCNLayer", "RGCNLayer", "GATLayer", "GNNLinkPredictor", "GCN", "RGCN", "GAT"]
