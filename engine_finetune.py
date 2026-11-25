# Copyright (c) Meta Platforms, Inc. and affiliates.

# All rights reserved.

# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""The training loop and fixed-threshold ReMoT evaluation."""

import math
from contextlib import nullcontext

import numpy as np
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel
from scipy.special import softmax
from sklearn.metrics import average_precision_score, f1_score

from utils import adjust_learning_rate, gather_objects, rank, world_size


def _device_batch(batch, device):
    views = {name: batch[name].to(device, non_blocking=True) for name in ('rgb', 'dwt') if name in batch}
    return views, batch['target'].to(device, non_blocking=True)


def train_one_epoch(model, criterion, loader, optimizer, device, epoch, args):
    model.train()
    module = model.module if isinstance(model, DistributedDataParallel) else model
    progress = (epoch + 1) / args.epochs
    if progress <= 0.3:
        module.lambda_fuse, module.lambda_mod = 0.5, 0.5
    elif progress >= 0.9:
        module.lambda_fuse, module.lambda_mod = 1.0, 0.0
    else:
        module.lambda_fuse, module.lambda_mod = 1.0, 0.1

    running_loss, updates = 0.0, 0
    steps = len(loader)
    optimizer.zero_grad(set_to_none=True)
    for step, batch in enumerate(loader):
        if step % args.update_freq == 0:
            lr = adjust_learning_rate(optimizer, epoch + step / steps, args)
            window = min(args.update_freq, steps - step)
        inputs, targets = _device_batch(batch, device)
        update = (step + 1) % args.update_freq == 0 or step + 1 == steps
        sync = model.no_sync() if isinstance(model, DistributedDataParallel) and not update else nullcontext()
        with sync:
            loss = module.get_losses(model(inputs), targets, criterion)['overall_loss']
            if world_size() > 1:
                # DDP averages gradients. Normalize weighted CE over the global microbatch.
                local_weight = criterion.weight[targets].sum()
                total_weight = local_weight.clone()
                dist.all_reduce(total_weight)
                loss = loss * (world_size() * local_weight / total_weight)
            value = loss.detach().item()
            if not math.isfinite(value):
                raise FloatingPointError(f'Non-finite loss at epoch {epoch}, step {step}: {value}')
            running_loss += value
            (loss / window).backward()
        if update:
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            updates += 1
        if (step + 1) % 20 == 0 and rank() == 0:
            print(f'Epoch {epoch} [{step + 1}/{steps}] loss={running_loss / (step + 1):.5f} lr={lr:.8f}',
                  flush=True)
    mean_loss = sum(gather_objects(running_loss)) / (steps * world_size())
    return {'loss': mean_loss, 'lr': lr, 'optimizer_updates': updates}


@torch.no_grad()
def predict_scores(loader, model, device):
    model.eval()
    labels, logits = [], []
    for batch in loader:
        inputs, targets = _device_batch(batch, device)
        logits.append(model(inputs)['cls'].cpu().numpy())
        labels.append(targets.cpu().numpy())

    local = (np.concatenate(labels), softmax(np.concatenate(logits), axis=1)[:, 1]) if labels else (
        np.empty(0, dtype=np.int64), np.empty(0, dtype=np.float32))
    parts = gather_objects(local)
    return tuple(np.concatenate(arrays) for arrays in zip(*parts))


def evaluate(loader, model, device):
    return classification_metrics(*predict_scores(loader, model, device))


def classification_metrics(targets, scores):
    if not np.isfinite(scores).all():
        raise FloatingPointError('Evaluation produced a non-finite fake probability.')
    predictions = scores > 0.5
    correct = predictions == targets
    real, fake = targets == 0, targets == 1
    real_acc = float(correct[real].mean()) if real.any() else None
    fake_acc = float(correct[fake].mean()) if fake.any() else None
    both = real_acc is not None and fake_acc is not None
    return {
        'accuracy': float(correct.mean()),
        'real_accuracy': real_acc,
        'fake_accuracy': fake_acc,
        'balanced_accuracy': (real_acc + fake_acc) / 2 if both else (
            fake_acc if fake_acc is not None else real_acc),
        'avg precision': float(average_precision_score(targets, scores)) if both else None,
        'f1_score': float(f1_score(targets, predictions, zero_division=0)) if both else None,
        'fnr': 1.0 - fake_acc if fake_acc is not None else None,
    }
