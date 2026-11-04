import argparse

import yaml

from heastia.pretraining.trainer import train


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--resume", default=None)
    ap.add_argument("--max-steps", type=int, default=None)
    ap.add_argument("--batch-size", type=int, default=None)
    args = ap.parse_args()
    with open(args.config) as fh:
        cfg = yaml.safe_load(fh)
    if args.resume:
        cfg["resume"] = args.resume
    if args.max_steps is not None:
        cfg["optim"]["max_steps"] = args.max_steps
    if args.batch_size is not None:
        cfg["optim"]["batch_size"] = args.batch_size
    train(cfg)


if __name__ == "__main__":
    main()
