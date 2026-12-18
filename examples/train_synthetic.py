"""Train the set-prediction detector on the self-contained synthetic dataset.

Example::

    python examples/train_synthetic.py --epochs 20 --batch-size 8 --save runs/prism.pt
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from prism.data import SyntheticShapes, collate_fn
from prism.models import PrismDetector, SetCriterion


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--samples", type=int, default=1200)
    parser.add_argument("--image-size", type=int, default=128)
    parser.add_argument("--width", type=float, default=0.25)
    parser.add_argument("--save", type=Path, default=None)
    parser.add_argument("--seed", type=int, default=0)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    torch.manual_seed(args.seed)

    dataset = SyntheticShapes(
        num_samples=args.samples, image_size=args.image_size, seed=args.seed
    )
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=True,
        collate_fn=collate_fn,
        num_workers=0,
    )

    model = PrismDetector(num_classes=3, width_mult=args.width)
    criterion = SetCriterion(num_classes=3)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)

    for epoch in range(1, args.epochs + 1):
        model.train()
        started = time.time()
        totals = {"loss_ce": 0.0, "loss_bbox": 0.0, "loss_giou": 0.0}
        for images, targets in loader:
            optimizer.zero_grad(set_to_none=True)
            losses = criterion(model(images), targets)
            loss = sum(losses.values())
            loss.backward()
            optimizer.step()
            for key, value in losses.items():
                totals[key] += float(value.detach())
        batches = max(len(loader), 1)
        summary = " ".join(
            f"{key}={value / batches:.4f}" for key, value in totals.items()
        )
        print(
            f"epoch {epoch:02d}/{args.epochs}  {summary}  "
            f"({time.time() - started:.1f}s)",
            flush=True,
        )

    if args.save is not None:
        args.save.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {"model": model.state_dict(), "config": vars(args)}, args.save
        )
        print(f"saved checkpoint to {args.save}")


if __name__ == "__main__":
    main()
