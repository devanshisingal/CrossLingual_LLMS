"""
Graph-Augmented Transformer Attention:
Attention(Q, K, V) = Softmax(QK^T / sqrt(d) + lambda * G) V
Supports Static Graph, Random Graph, and Learned Graph.
"""
import torch
import torch.nn as nn
import math

class GraphAugmentedSelfAttention(nn.Module):
    def __init__(self, d_model=256, nhead=8, lambda_graph=1.0, learned_graph=False):
        super().__init__()
        self.d_model = d_model
        self.nhead = nhead
        self.d_k = d_model // nhead
        self.lambda_graph = lambda_graph
        self.learned_graph = learned_graph

        self.q_proj = nn.Linear(d_model, d_model)
        self.k_proj = nn.Linear(d_model, d_model)
        self.v_proj = nn.Linear(d_model, d_model)
        self.out_proj = nn.Linear(d_model, d_model)

        if self.learned_graph:
            # Bilinear projection to learn graph edges dynamically
            self.W_g = nn.Parameter(torch.randn(nhead, self.d_k, self.d_k) * 0.02)

    def forward(self, x, graph_matrix=None, causal_mask=True):
        B, S, D = x.size()
        
        Q = self.q_proj(x).view(B, S, self.nhead, self.d_k).transpose(1, 2)
        K = self.k_proj(x).view(B, S, self.nhead, self.d_k).transpose(1, 2)
        V = self.v_proj(x).view(B, S, self.nhead, self.d_k).transpose(1, 2)

        # Standard scaled dot-product attention scores
        scores = torch.matmul(Q, K.transpose(-2, -1)) / math.sqrt(self.d_k)

        # Inject Graph Bias: lambda * G
        if self.learned_graph:
            # G_ij = Q W_g K^T
            learned_G = torch.einsum('bhid,hde,bhje->bhij', Q, self.W_g, K)
            scores = scores + self.lambda_graph * torch.sigmoid(learned_G)
        elif graph_matrix is not None:
            # Broadcast graph adjacency matrix (B, S, S) across heads
            scores = scores + self.lambda_graph * graph_matrix.unsqueeze(1)

        if causal_mask:
            mask = torch.triu(torch.full((S, S), float('-inf'), device=x.device), diagonal=1)
            scores = scores + mask.unsqueeze(0).unsqueeze(0)

        attn_weights = torch.softmax(scores, dim=-1)
        out = torch.matmul(attn_weights, V)
        out = out.transpose(1, 2).contiguous().view(B, S, D)
        return self.out_proj(out)
