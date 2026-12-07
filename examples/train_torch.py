"""Train a small classifier with PyTorch and track everything with ounce.

    python examples/train_torch.py                 # one run
    python examples/train_torch.py --lr 0.3 --name hot --slow   # another, slowed down to watch
    ounce ui                                       # in a second terminal

The data is generated on the fly (three interleaved spirals), so there is
nothing to download. Tracked: training and validation metrics, the learning
rate, an event per epoch, weight and gradient distributions, and the best
checkpoint as an artifact.
"""

from __future__ import annotations

import argparse
import math
import time
from pathlib import Path

import ounce
import torch
from torch import nn


def spirals(n: int, classes: int, noise: float, generator: torch.Generator) -> tuple[torch.Tensor, torch.Tensor]:
    labels = torch.arange(classes).repeat_interleave(n)
    radius = torch.linspace(0.05, 1.0, n).repeat(classes)
    angle = radius * 4.5 + labels * (2 * math.pi / classes)
    angle = angle + torch.randn(n * classes, generator=generator) * noise
    points = torch.stack([radius * angle.cos(), radius * angle.sin()], dim=1)
    return points, labels


def accuracy(logits: torch.Tensor, labels: torch.Tensor) -> float:
    return (logits.argmax(dim=1) == labels).float().mean().item()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--lr", type=float, default=0.05)
    parser.add_argument("--hidden", type=int, default=64)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--optimizer", choices=["adam", "sgd"], default="adam")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--name", default=None)
    parser.add_argument("--slow", action="store_true", help="pause between steps, to watch the run live")
    args = parser.parse_args()

    # The whole argparse namespace becomes the run's config.
    run = ounce.init(project="spirals", name=args.name, config=args, tags=[args.optimizer])

    generator = torch.Generator().manual_seed(args.seed)
    torch.manual_seed(args.seed)
    train_x, train_y = spirals(400, 3, 0.15, generator)
    val_x, val_y = spirals(100, 3, 0.15, generator)

    model = nn.Sequential(
        nn.Linear(2, args.hidden),
        nn.Tanh(),
        nn.Linear(args.hidden, args.hidden),
        nn.Tanh(),
        nn.Linear(args.hidden, 3),
    )
    if args.optimizer == "adam":
        optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    else:
        optimizer = torch.optim.SGD(model.parameters(), lr=args.lr, momentum=0.9)
    steps_per_epoch = math.ceil(len(train_x) / args.batch_size)
    # Saying how many steps there will be lets `ounce ls` and the dashboard
    # show how far along the run is and how long it has left.
    run.total_steps = args.epochs * steps_per_epoch
    schedule = torch.optim.lr_scheduler.OneCycleLR(optimizer, max_lr=args.lr, total_steps=args.epochs * steps_per_epoch)
    loss_fn = nn.CrossEntropyLoss()

    # Record how every layer's weights and gradients are distributed, every 50 steps.
    run.watch(model, every=50)

    checkpoint = Path("spirals-model.pt")
    best = 0.0
    step = 0
    for epoch in range(args.epochs):
        model.train()
        order = torch.randperm(len(train_x), generator=generator)
        for start in range(0, len(order), args.batch_size):
            batch = order[start : start + args.batch_size]
            optimizer.zero_grad()
            logits = model(train_x[batch])
            loss = loss_fn(logits, train_y[batch])
            loss.backward()
            grad_norm = nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()
            schedule.step()
            # Tensors with one element can be logged as they are.
            run.log(
                {
                    "train/loss": loss,
                    "train/acc": accuracy(logits, train_y[batch]),
                    "grad_norm": grad_norm,
                    "lr": schedule.get_last_lr()[0],
                },
                step=step,
            )
            step += 1
            if args.slow:
                time.sleep(0.02)

        model.eval()
        with torch.no_grad():
            logits = model(val_x)
            val_loss, val_acc = loss_fn(logits, val_y).item(), accuracy(logits, val_y)
        # Same step as the last training batch, so the curves line up.
        run.log({"val/loss": val_loss, "val/acc": val_acc, "epoch": epoch}, step=step - 1)
        run.event(f"epoch {epoch} done", val_acc=round(val_acc, 4))
        # What is printed is kept with the run: `ounce logs` shows it again.
        print(f"epoch {epoch}: val loss {val_loss:.4f}, val acc {val_acc:.3f}")

        if not math.isfinite(val_loss):
            run.event("validation loss is not finite, stopping", level="error")
            run.finish("failed", "training diverged")
            return
        if val_acc > best:
            best = val_acc
            torch.save(model.state_dict(), checkpoint)
            run.log_artifact(checkpoint, name="model", kind="model", aliases=["best"], metadata={"val_acc": val_acc})
        # `ounce stop` from another terminal ends training here, after a
        # whole epoch and with the best checkpoint saved.
        if run.should_stop():
            print(f"asked to stop: {run.stop_reason or 'no reason given'}")
            break

    run.summary.update(best_val_acc=best, parameters=sum(p.numel() for p in model.parameters()))
    run.finish()
    checkpoint.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
