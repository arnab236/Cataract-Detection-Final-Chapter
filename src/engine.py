"""
Shared train / evaluate loops used by both the binary and severity tasks.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F
from tqdm import tqdm


def run_epoch(model, loader, loss_fn, optimizer, device, cfg,
              train: bool, use_gain_mining: bool = True):
    model.train(train)
    total_loss, n = 0.0, 0
    all_true, all_pred, all_prob = [], [], []

    ctx = torch.enable_grad() if train else torch.no_grad()
    desc = "train" if train else "eval"
    with ctx:
        for images, classical, labels in tqdm(loader, desc=desc, leave=False):
            images = images.to(device)
            classical = classical.to(device)
            labels = labels.to(device)

            out = model(images, classical, mine_attention=(train and use_gain_mining))
            logits = out["logits"]
            loss = loss_fn(logits, labels)

            # GAIN attention-mining loss: erasing the attended region should make
            # the (positive) cataract score DROP -> attention learns to localise.
            if train and use_gain_mining and "mining_logits" in out:
                mining_prob = F.softmax(out["mining_logits"], dim=1)
                # push down the probability mass on the TRUE class after erasing
                true_prob_after_erase = mining_prob.gather(
                    1, labels.unsqueeze(1)).squeeze(1)
                loss = loss + 0.1 * true_prob_after_erase.mean()

            if train:
                optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
                optimizer.step()

            bs = labels.size(0)
            total_loss += loss.item() * bs
            n += bs

            prob = F.softmax(logits, dim=1).detach().cpu().numpy()
            all_prob.append(prob)
            all_pred.append(prob.argmax(axis=1))
            all_true.append(labels.cpu().numpy())

    all_true = np.concatenate(all_true)
    all_pred = np.concatenate(all_pred)
    all_prob = np.concatenate(all_prob)
    return {
        "loss": total_loss / max(n, 1),
        "y_true": all_true,
        "y_pred": all_pred,
        "y_prob": all_prob,
    }


@torch.no_grad()
def predict_loader(model, loader, device):
    """Return y_true, y_pred, y_prob (full softmax) for a loader."""
    model.eval()
    all_true, all_prob = [], []
    for images, classical, labels in tqdm(loader, desc="predict", leave=False):
        images = images.to(device)
        classical = classical.to(device)
        out = model(images, classical)
        prob = F.softmax(out["logits"], dim=1).cpu().numpy()
        all_prob.append(prob)
        all_true.append(labels.numpy())
    all_true = np.concatenate(all_true)
    all_prob = np.concatenate(all_prob)
    all_pred = all_prob.argmax(axis=1)
    return all_true, all_pred, all_prob
