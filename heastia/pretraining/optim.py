import math


def _is_no_decay(name, param):
    return param.ndim <= 1 or name.split(".")[-1] == "mask_token"


def build_param_groups(named_params, weight_decay):
    decay, no_decay = [], []
    for name, p in named_params:
        if p.requires_grad:
            (no_decay if _is_no_decay(name, p) else decay).append(p)
    return [
        {"params": decay, "weight_decay": weight_decay, "group_name": "decay"},
        {"params": no_decay, "weight_decay": 0.0, "group_name": "no_decay"},
    ]


def load_optimizer_state(opt, saved, named_params):
    by_group = {"decay": [], "no_decay": []}
    for name, p in named_params:
        by_group["no_decay" if _is_no_decay(name, p) else "decay"].append(name)
    order = [None] * sum(len(g["params"]) for g in saved["param_groups"])
    for g in saved["param_groups"]:
        names = by_group.get(g.get("group_name"))
        if names is None or len(names) != len(g["params"]):
            raise RuntimeError("optimizer state does not match the current parameter groups")
        for slot, name in zip(g["params"], names):
            order[slot] = name

    id_to_name = {id(p): n for n, p in named_params}
    name_to_idx = {}
    for group in opt.param_groups:
        for p in group["params"]:
            name_to_idx[id_to_name[id(p)]] = len(name_to_idx)

    sd = opt.state_dict()
    sd["state"] = {name_to_idx[order[int(i)]]: st for i, st in saved["state"].items()
                   if order[int(i)] in name_to_idx}
    opt.load_state_dict(sd)


def cosine_lr(step, peak, warmup, max_steps):
    if step < warmup:
        return peak * step / warmup
    prog = (step - warmup) / max(1, max_steps - warmup)
    return peak * 0.5 * (1 + math.cos(math.pi * prog))
