import os
import random
import time

import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler

from heastia.pretraining.data import (CachedHeartROI, HeartSegmenter, SSLVolumeDataset, augment_default_config,
                         augment_roi_grid, augment_volume, case_id, sample_augment_params,
                         to_three_windows)
from heastia.pretraining.masking import sample_masks
from heastia.pretraining.models import (JEPAPredictor, ViT3DEncoder, build_teacher, ema_update, gather_tokens,
                           momentum_schedule)
from heastia.pretraining.optim import build_param_groups, cosine_lr, load_optimizer_state


def _dist_info():
    if "RANK" in os.environ and "WORLD_SIZE" in os.environ:
        return (int(os.environ["RANK"]), int(os.environ["WORLD_SIZE"]),
                int(os.environ.get("LOCAL_RANK", 0)))
    return 0, 1, 0


def _save(out_dir, student, teacher, predictor, opt, step, cfg, tag):
    payload = {
        "student": student.state_dict(), "teacher": teacher.state_dict(),
        "predictor": predictor.state_dict(), "opt": opt.state_dict(), "step": step,
        "cfg": cfg,
        "rng": {"torch": torch.get_rng_state(), "numpy": np.random.get_state(),
                "python": random.getstate()},
    }
    for name in (f"ckpt_{tag}.pt", "ckpt_last.pt"):
        tmp = os.path.join(out_dir, name + ".tmp")
        torch.save(payload, tmp)
        os.replace(tmp, os.path.join(out_dir, name))
    print(f"[ckpt] saved {tag}", flush=True)


def train(cfg):
    rank, world, local_rank = _dist_info()
    ddp = world > 1
    device = f"cuda:{local_rank}"
    torch.cuda.set_device(local_rank)
    is_main = rank == 0
    if ddp:
        dist.init_process_group("nccl")

    seed = cfg["experiment"]["seed"] + rank
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    out_dir = cfg["experiment"]["out_dir"]
    if is_main:
        os.makedirs(out_dir, exist_ok=True)

    m = cfg["model"]
    student = ViT3DEncoder(in_chans=m["in_chans"], embed_dim=m["embed_dim"], depth=m["depth"],
                           heads=m["heads"], mlp_ratio=m["mlp_ratio"],
                           patch_size=tuple(m["patch_size"]), qk_norm=m["qk_norm"]).to(device)
    predictor = JEPAPredictor(encoder_dim=m["embed_dim"], pred_dim=m["predictor_dim"],
                              depth=m["predictor_depth"], heads=m["predictor_heads"],
                              qk_norm=m["qk_norm"]).to(device)
    if ddp:
        for p in list(student.parameters()) + list(predictor.parameters()):
            dist.broadcast(p.data, src=0)
    teacher = build_teacher(student).to(device)

    volume_shape = tuple(cfg["data"]["target_shape"])
    grid = student.patch_embed.grid_size(volume_shape)
    hc = cfg["heart_roi"]
    heart = CachedHeartROI(HeartSegmenter(hc["model_path"], device=device), grid,
                           cache_root=hc["cache_root"], enabled=hc.get("cache", True))

    student_ddp = DDP(student, device_ids=[local_rank]) if ddp else student
    predictor_ddp = DDP(predictor, device_ids=[local_rank]) if ddp else predictor

    o = cfg["optim"]
    trainable = list(student.parameters()) + list(predictor.parameters())
    named = ([(f"student.{n}", p) for n, p in student.named_parameters()]
             + [(f"predictor.{n}", p) for n, p in predictor.named_parameters()])
    opt = torch.optim.AdamW(build_param_groups(named, o["weight_decay"]),
                            lr=o["lr"], betas=tuple(o["betas"]))
    max_steps = o["max_steps"]
    warmup = max(1, int(o["warmup_fraction"] * max_steps))
    mom = momentum_schedule(cfg["ema"]["start"], cfg["ema"]["end"], max_steps)

    start_step = 0
    resume = cfg.get("resume")
    if resume:
        ck = torch.load(resume, map_location=device, weights_only=False)
        student.load_state_dict(ck["student"])
        teacher.load_state_dict(ck["teacher"])
        predictor.load_state_dict(ck["predictor"])
        load_optimizer_state(opt, ck["opt"], named)
        start_step = ck["step"]
        if "rng" in ck:
            torch.set_rng_state(ck["rng"]["torch"].cpu())
            np.random.set_state(ck["rng"]["numpy"])
            random.setstate(ck["rng"]["python"])
        if is_main:
            print(f"[resume] {resume} at step {start_step}", flush=True)

    aug_cfg = {**augment_default_config(), **cfg.get("augment", {})}
    aug_on = bool(aug_cfg["enabled"])
    win_jitter = float(aug_cfg["window_jitter"]) if aug_on else 0.0

    ds = SSLVolumeDataset(cfg["data"]["manifest"], volume_shape)
    sampler = DistributedSampler(ds, num_replicas=world, rank=rank, shuffle=True) if ddp else None
    nw = cfg["data"]["num_workers"]
    loader = DataLoader(ds, batch_size=o["batch_size"], shuffle=sampler is None, sampler=sampler,
                        num_workers=nw, pin_memory=True, drop_last=True,
                        persistent_workers=nw > 0,
                        prefetch_factor=cfg["data"].get("prefetch_factor", 2) if nw > 0 else None)

    mk = cfg["masking"]
    n_masks = int(mk.get("n_masks", 1))
    mask_kw = dict(context_ratio=mk["context_ratio"], target_ratio=mk["target_ratio"],
                   patch_drop=mk["patch_drop"], npred_blocks=mk["npred_blocks"],
                   block_scale=tuple(mk["block_scale"]), heart_frac=mk["heart_frac"],
                   n_heart_blocks=mk["n_heart_blocks"], ctx_avoid_tries=mk["ctx_avoid_tries"],
                   heart_weight_alpha=mk["heart_weight_alpha"])
    if is_main:
        print(f"[model] patch {tuple(m['patch_size'])} grid {grid} "
              f"tokens {grid[0] * grid[1] * grid[2]} n_masks {n_masks}", flush=True)

    aug_gen = torch.Generator(device=device)
    aug_gen.manual_seed(4242 + rank)
    amp_dtype = torch.bfloat16 if o["precision"] == "bf16" else torch.float16
    step = start_step
    t0 = time.time()
    student_ddp.train()
    predictor_ddp.train()
    epoch = step // max(1, len(loader))

    while step < max_steps:
        if sampler is not None:
            sampler.set_epoch(epoch)
        for batch in loader:
            if step >= max_steps:
                break
            hu = batch["hu"].to(device, non_blocking=True)
            ids = [case_id(p) for p in batch["path"]]
            lr = cosine_lr(step, o["lr"], warmup, max_steps)
            for g in opt.param_groups:
                g["lr"] = lr

            with torch.no_grad():
                roi = heart(hu.unsqueeze(1), ids)
                if aug_on:
                    ap = sample_augment_params(aug_cfg, hu.shape[0], device, aug_gen)
                    hu = augment_volume(hu, ap, aug_gen)
                    roi = augment_roi_grid(roi, grid, volume_shape, ap)

            base_seed = step * world + rank
            masks = []
            for j in range(n_masks):
                ci, ti = sample_masks(grid, hu.shape[0], heart_prior=roi,
                                      seed=base_seed if j == 0 else base_seed * 977 + j, **mask_kw)
                masks.append((ci.to(device), ti.to(device)))

            if win_jitter > 0:
                wl_j = (torch.rand(hu.shape[0], device=device) * 2 - 1) * win_jitter
                ww_j = (torch.rand(hu.shape[0], device=device) * 2 - 1) * win_jitter
            else:
                wl_j = ww_j = None

            with torch.autocast("cuda", dtype=amp_dtype):
                ct = to_three_windows(hu, wl_jitter=wl_j, ww_jitter=ww_j)
                with torch.no_grad():
                    tgt_tokens, _ = teacher(ct)
                pos_full = student.pos_embed(grid, device)
                loss = ct.new_zeros(())
                for j, (ci, ti) in enumerate(masks):
                    targets = gather_tokens(tgt_tokens, ti)
                    ctx_emb, _ = student_ddp(ct, keep_idx=ci)
                    pred = predictor_ddp(ctx_emb, ci, ti, pos_full)
                    loss = loss + F.smooth_l1_loss(pred, targets.detach())
                    if j == 0:
                        pred0, targets0 = pred, targets
                loss = loss / n_masks

            opt.zero_grad(set_to_none=True)
            loss.backward()
            gnorm = torch.nn.utils.clip_grad_norm_(trainable, o["grad_clip"])
            opt.step()
            ema_update(teacher, student, mom[step])

            if is_main and step % cfg["logging"]["log_every"] == 0:
                with torch.no_grad():
                    tvar = targets0.float().std(dim=1).mean().item()
                    pvar = pred0.float().std(dim=1).mean().item()
                    henr = (torch.gather(roi, 1, masks[0][1]).mean().item()
                            / max(roi.mean().item(), 1e-6))
                rate = (step - start_step + 1) / (time.time() - t0)
                print(f"step {step:6d} | loss {loss.item():.4f} | lr {lr:.2e} | gnorm {gnorm:.2f} "
                      f"| tvar {tvar:.4f} | pvar {pvar:.4f} | henr {henr:.2f} "
                      f"| m {mom[step]:.5f} | {rate:.2f} it/s", flush=True)

            if is_main and step > start_step and step % cfg["logging"]["ckpt_every"] == 0:
                _save(out_dir, student, teacher, predictor, opt, step, cfg, f"step{step}")
            step += 1
        epoch += 1

    if is_main:
        _save(out_dir, student, teacher, predictor, opt, step, cfg, "final")
        print("done", flush=True)
    if ddp:
        dist.destroy_process_group()
