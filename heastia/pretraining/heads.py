import torch
import torch.nn as nn


class ClassQueryReadout(nn.Module):
    def __init__(self, dim, n_class=9, heads=6, mlp_ratio=4.0, p_drop=0.1):
        super().__init__()
        self.q = nn.Parameter(torch.randn(n_class, dim) * 0.02)
        self.norm_kv = nn.LayerNorm(dim)
        self.norm_q = nn.LayerNorm(dim)
        self.attn = nn.MultiheadAttention(dim, heads, dropout=p_drop, batch_first=True)
        self.norm2 = nn.LayerNorm(dim)
        self.mlp = nn.Sequential(
            nn.Linear(dim, int(dim * mlp_ratio)), nn.GELU(), nn.Dropout(p_drop),
            nn.Linear(int(dim * mlp_ratio), dim), nn.Dropout(p_drop))
        self.out_w = nn.Parameter(torch.randn(n_class, dim) * 0.02)
        self.out_b = nn.Parameter(torch.zeros(n_class))

    def forward(self, tok, attn_bias=None):
        B = tok.shape[0]
        kv = self.norm_kv(tok)
        q = self.norm_q(self.q).unsqueeze(0).expand(B, -1, -1)
        attn_mask = None
        if attn_bias is not None:
            n_class, heads, n_tok = self.q.shape[0], self.attn.num_heads, attn_bias.shape[-1]
            attn_mask = (attn_bias.unsqueeze(1).unsqueeze(1)
                         .expand(B, heads, n_class, n_tok)
                         .reshape(B * heads, n_class, n_tok))
        x, _ = self.attn(q, kv, kv, need_weights=False, attn_mask=attn_mask)
        x = x + self.mlp(self.norm2(x))
        return (x * self.out_w.unsqueeze(0)).sum(-1) + self.out_b


class CrossAttnHead(nn.Module):
    def __init__(self, in_dim=768, dim=384, n_tok=980, n_class=9, p_drop=0.1):
        super().__init__()
        self.proj = nn.Linear(in_dim, dim)
        self.pos = nn.Parameter(torch.randn(1, n_tok, dim) * 0.02)
        self.drop = nn.Dropout(p_drop)
        self.readout = ClassQueryReadout(dim, n_class, heads=6, p_drop=p_drop)

    def forward(self, tok, attn_bias=None):
        return self.readout(self.drop(self.proj(tok) + self.pos), attn_bias=attn_bias)
