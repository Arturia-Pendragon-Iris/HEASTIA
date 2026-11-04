import numpy as np
import torch


def _rand_block(grid, scale, rng, centre=None):
    g = np.array(grid)
    size = np.maximum(1, np.round(g * scale ** (1.0 / 3.0)).astype(int))
    if centre is None:
        centre = np.array([rng.integers(0, g[i]) for i in range(3)])
    lo = np.asarray(centre) - size // 2
    start = np.maximum(lo, 0)
    stop = np.maximum(np.minimum(lo + size, g), start + 1)
    return tuple(slice(int(start[i]), int(stop[i])) for i in range(3))


def _roi_centre(roi_flat, grid, rng, jitter=1):
    w = roi_flat.reshape(grid)
    idx = np.argwhere(w > 0.5)
    if len(idx) == 0:
        peak = w.max()
        if peak <= 0:
            return None
        idx = np.argwhere(w >= 0.5 * peak)
    c = idx[rng.integers(len(idx))]
    if jitter:
        c = c + rng.integers(-jitter, jitter + 1, 3)
    return np.clip(c, 0, np.array(grid) - 1)


def _sample_fixed(pool_idx, k, weights, rng):
    if len(pool_idx) == 0:
        pool_idx = np.arange(1)
    if len(pool_idx) < k:
        fill = rng.choice(pool_idx, size=k - len(pool_idx), replace=True)
        return np.concatenate([pool_idx, fill])
    w = None
    if weights is not None:
        w = weights.astype(np.float64)
        w = w / w.sum() if w.sum() > 0 else None
    return rng.choice(pool_idx, size=k, replace=False, p=w)


def sample_masks(grid, batch_size, heart_prior=None, context_ratio=0.20, target_ratio=0.50,
                 patch_drop=0.20, npred_blocks=4, block_scale=(0.15, 0.40),
                 complement_scale=(0.15, 0.35), heart_frac=1.0, n_heart_blocks=1,
                 ctx_avoid_tries=12, heart_weight_alpha=8.0, seed=None):
    g0, g1, g2 = grid
    N = g0 * g1 * g2
    K = max(1, round(context_ratio * N))
    T = max(1, round(target_ratio * N))
    rng = np.random.default_rng(seed)
    lin = np.arange(N)
    hp = heart_prior.detach().cpu().numpy() if heart_prior is not None else None

    ctx_all, tgt_all = [], []
    for b in range(batch_size):
        if rng.random() < 0.5:
            target_mask = np.zeros(grid, dtype=bool)
            hc = _roi_centre(hp[b], grid, rng) if hp is not None else None
            for j in range(npred_blocks):
                s = rng.uniform(*block_scale)
                c = hc if (hc is not None and j < n_heart_blocks) else None
                target_mask[_rand_block(grid, s, rng, centre=c)] = True
        else:
            if hp is not None:
                best, best_cov = None, None
                for _ in range(ctx_avoid_tries):
                    sl = _rand_block(grid, rng.uniform(*complement_scale), rng)
                    cov = hp[b].reshape(grid)[sl].sum()
                    if best_cov is None or cov < best_cov:
                        best, best_cov = sl, cov
                sl = best
            else:
                sl = _rand_block(grid, rng.uniform(*complement_scale), rng)
            target_mask = np.ones(grid, dtype=bool)
            target_mask[sl] = False

        target_flat = target_mask.reshape(-1)
        tgt_pool = lin[target_flat]
        ctx_pool = lin[~target_flat]

        if len(ctx_pool) > 0 and patch_drop > 0:
            keep = rng.random(len(ctx_pool)) >= patch_drop
            if keep.any():
                ctx_pool = ctx_pool[keep]

        tw = None
        if hp is not None and rng.random() < heart_frac and len(tgt_pool) > 0:
            tw = 1.0 + heart_weight_alpha * hp[b][tgt_pool]

        ctx_all.append(_sample_fixed(ctx_pool, K, None, rng))
        tgt_all.append(_sample_fixed(tgt_pool, T, tw, rng))

    return (torch.from_numpy(np.stack(ctx_all)).long(),
            torch.from_numpy(np.stack(tgt_all)).long())
