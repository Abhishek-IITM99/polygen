"""Training loop for the conditional SELFIES generator."""

from __future__ import annotations

import time

import torch
from torch.utils.data import DataLoader

from .model import ConditionalGPT


@torch.no_grad()
def evaluate_loss(model, loader, device, max_batches: int = 50) -> float:
    model.eval()
    losses = []
    for i, (x, y, cond) in enumerate(loader):
        if i >= max_batches:
            break
        x, y, cond = x.to(device), y.to(device), cond.to(device)
        _, loss = model(x, cond, y)
        losses.append(loss.item())
    model.train()
    return sum(losses) / max(len(losses), 1)


def train_generator(
    model: ConditionalGPT,
    train_ds,
    val_ds,
    *,
    epochs: int = 30,
    batch_size: int = 64,
    lr: float = 3e-4,
    weight_decay: float = 0.01,
    device: str = "cpu",
    log_every: int = 1,
):
    model.to(device)
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False)
    optim = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)

    history = []
    best_val = float("inf")
    best_state = None
    for epoch in range(epochs):
        t0 = time.time()
        model.train()
        running = 0.0
        for x, y, cond in train_loader:
            x, y, cond = x.to(device), y.to(device), cond.to(device)
            _, loss = model(x, cond, y)
            optim.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optim.step()
            running += loss.item()
        train_loss = running / len(train_loader)
        val_loss = evaluate_loss(model, val_loader, device)
        history.append({"epoch": epoch, "train_loss": train_loss, "val_loss": val_loss})
        if val_loss < best_val:
            best_val = val_loss
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        if epoch % log_every == 0 or epoch == epochs - 1:
            print(
                f"epoch {epoch:3d} | train {train_loss:.4f} | val {val_loss:.4f} "
                f"| {time.time() - t0:.1f}s"
            )

    if best_state is not None:
        model.load_state_dict(best_state)  # restore best-val checkpoint
    return history, best_val
