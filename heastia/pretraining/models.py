import copy

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def gather_tokens(x, idx):
    return torch.gather(x, 1, idx.unsqueeze(-1).expand(-1, -1, x.shape[-1]))


def _sincos_1d(pos, dim):
    omega = np.arange(dim // 2, dtype=np.float64) / (dim / 2.0)
    omega = 1.0 / (10000 ** omega)
    out = pos[:, None].astype(np.float64) * omega[None, :]
    return np.concatenate([np.sin(out), np.cos(out)], axis=1)


def build_3d_sincos(grid, dim):
    if dim % 3 != 0 or (dim // 3) % 2 != 0:
        raise ValueError("embed_dim must be divisible by 6 for 3D sin-cos embedding")
    d = dim // 3
    coords = np.stack(np.meshgrid(*[np.arange(g) for g in grid], indexing="ij"),
                      axis=-1).reshape(-1, 3)
    emb = np.concatenate([_sincos_1d(coords[:, i], d) for i in range(3)], axis=1)
    return torch.from_numpy(emb).float()


class PatchEmbed3D(nn.Module):
    def __init__(self, in_chans=3, embed_dim=768, patch_size=(16, 16, 8)):
        super().__init__()
        self.patch_size = tuple(patch_size)
        self.proj = nn.Conv3d(in_chans, embed_dim,
                              kernel_size=self.patch_size, stride=self.patch_size)

    def grid_size(self, volume_shape):
        return tuple(v // p for v, p in zip(volume_shape, self.patch_size))

    def forward(self, x):
        x = self.proj(x)
        grid = tuple(x.shape[2:])
        return x.flatten(2).transpose(1, 2), grid


class Attention(nn.Module):
    def __init__(self, dim, heads, qk_norm=True):
        super().__init__()
        self.heads = heads
        self.qkv = nn.Linear(dim, dim * 3, bias=True)
        self.proj = nn.Linear(dim, dim)
        head_dim = dim // heads
        self.q_norm = nn.LayerNorm(head_dim) if qk_norm else nn.Identity()
        self.k_norm = nn.LayerNorm(head_dim) if qk_norm else nn.Identity()

    def forward(self, x):
        B, N, D = x.shape
        qkv = self.qkv(x).reshape(B, N, 3, self.heads, D // self.heads).permute(2, 0, 3, 1, 4)
        q, k, v = self.q_norm(qkv[0]), self.k_norm(qkv[1]), qkv[2]
        x = F.scaled_dot_product_attention(q, k, v)
        return self.proj(x.transpose(1, 2).reshape(B, N, D))


class Block(nn.Module):
    def __init__(self, dim, heads, mlp_ratio=4.0, qk_norm=True):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn = Attention(dim, heads, qk_norm=qk_norm)
        self.norm2 = nn.LayerNorm(dim)
        h = int(dim * mlp_ratio)
        self.mlp = nn.Sequential(nn.Linear(dim, h), nn.GELU(), nn.Linear(h, dim))

    def forward(self, x):
        x = x + self.attn(self.norm1(x))
        return x + self.mlp(self.norm2(x))


class ViT3DEncoder(nn.Module):
    def __init__(self, in_chans=3, embed_dim=768, depth=12, heads=12,
                 mlp_ratio=4.0, patch_size=(16, 16, 8), qk_norm=True):
        super().__init__()
        self.embed_dim = embed_dim
        self.patch_embed = PatchEmbed3D(in_chans, embed_dim, patch_size)
        self.blocks = nn.ModuleList(
            [Block(embed_dim, heads, mlp_ratio, qk_norm=qk_norm) for _ in range(depth)])
        self.norm = nn.LayerNorm(embed_dim)
        self._pos_cache = {}

    def pos_embed(self, grid, device):
        key = (tuple(grid), str(device))
        if key not in self._pos_cache:
            self._pos_cache[key] = build_3d_sincos(grid, self.embed_dim).to(device)
        return self._pos_cache[key]

    def tokenize(self, x):
        tok, grid = self.patch_embed(x)
        return tok + self.pos_embed(grid, tok.device).unsqueeze(0), grid

    def forward(self, x, keep_idx=None):
        tok, grid = self.tokenize(x)
        if keep_idx is not None:
            tok = gather_tokens(tok, keep_idx)
        for blk in self.blocks:
            tok = blk(tok)
        return self.norm(tok), grid


class JEPAPredictor(nn.Module):
    def __init__(self, encoder_dim=768, pred_dim=384, depth=4, heads=6,
                 mlp_ratio=4.0, qk_norm=True):
        super().__init__()
        self.embed_in = nn.Linear(encoder_dim, pred_dim)
        self.mask_token = nn.Parameter(torch.zeros(1, 1, pred_dim))
        nn.init.trunc_normal_(self.mask_token, std=0.02)
        self.pos_proj = nn.Linear(encoder_dim, pred_dim)
        self.blocks = nn.ModuleList(
            [Block(pred_dim, heads, mlp_ratio, qk_norm=qk_norm) for _ in range(depth)])
        self.norm = nn.LayerNorm(pred_dim)
        self.embed_out = nn.Linear(pred_dim, encoder_dim)

    def forward(self, ctx_emb, ctx_idx, tgt_idx, pos_full):
        B = ctx_emb.shape[0]
        pos = self.pos_proj(pos_full).unsqueeze(0).expand(B, -1, -1)
        ctx = self.embed_in(ctx_emb) + gather_tokens(pos, ctx_idx)
        tgt = self.mask_token.expand(B, tgt_idx.shape[1], -1) + gather_tokens(pos, tgt_idx)
        K = ctx.shape[1]
        x = torch.cat([ctx, tgt], dim=1)
        for blk in self.blocks:
            x = blk(x)
        return self.embed_out(self.norm(x[:, K:]))


def build_teacher(student):
    teacher = copy.deepcopy(student)
    for p in teacher.parameters():
        p.requires_grad = False
    return teacher.eval()


@torch.no_grad()
def ema_update(teacher, student, m):
    for pt, ps in zip(teacher.parameters(), student.parameters()):
        pt.data.mul_(m).add_(ps.detach().data, alpha=1.0 - m)
    for bt, bs in zip(teacher.buffers(), student.buffers()):
        bt.data.copy_(bs.data)


def momentum_schedule(start, end, total_steps):
    return [start + i * (end - start) / max(1, total_steps - 1) for i in range(total_steps)]


def load_encoder(ckpt_path, weights="teacher", device="cpu"):
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    m = ck["cfg"]["model"]
    enc = ViT3DEncoder(in_chans=m["in_chans"], embed_dim=m["embed_dim"], depth=m["depth"],
                       heads=m["heads"], mlp_ratio=m["mlp_ratio"],
                       patch_size=tuple(m["patch_size"]), qk_norm=bool(m.get("qk_norm", True)))
    enc.load_state_dict(ck[weights], strict=True)
    return enc.to(device).eval()
