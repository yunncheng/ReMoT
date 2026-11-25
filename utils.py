# Copyright (c) Meta Platforms, Inc. and affiliates.

# All rights reserved.

# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Command-line and learning-rate helpers."""

import argparse
import math
import os
import random

import numpy as np
import torch
import torch.distributed as dist


def world_size():
    return dist.get_world_size() if dist.is_initialized() else 1


def rank():
    return dist.get_rank() if dist.is_initialized() else 0


def init_device(name):
    device = torch.device(name)
    if int(os.environ.get('WORLD_SIZE', '1')) > 1:
        if device.type == 'cuda':
            device = torch.device('cuda', int(os.environ['LOCAL_RANK']))
            torch.cuda.set_device(device)
        backend = 'nccl' if device.type == 'cuda' and dist.is_nccl_available() else 'gloo'
        dist.init_process_group(backend=os.environ.get('TORCH_DISTRIBUTED_BACKEND', backend))
    return device


def gather_objects(value):
    if world_size() == 1:
        return [value]
    values = [None] * world_size()
    dist.all_gather_object(values, value)
    return values


def capture_rng_state(device):
    """Save the streams used by augmentation, data-loader seeding and positional jitter."""
    name, keys, pos, has_gauss, cached = np.random.get_state()
    return {
        'python': random.getstate(),
        'numpy': (name, keys.tolist(), pos, has_gauss, cached),
        'torch': torch.get_rng_state(),
        'cuda': torch.cuda.get_rng_state(device) if device.type == 'cuda' else None,
    }


def restore_rng_state(state, device):
    random.setstate(state['python'])
    name, keys, pos, has_gauss, cached = state['numpy']
    np.random.set_state((name, np.asarray(keys, dtype=np.uint32), pos, has_gauss, cached))
    torch.set_rng_state(state['torch'])
    if device.type == 'cuda' and state['cuda'] is not None:
        torch.cuda.set_rng_state(state['cuda'], device)


def str2bool(value):
    if value.lower() in {'true', 'yes', '1'}:
        return True
    if value.lower() in {'false', 'no', '0'}:
        return False
    raise argparse.ArgumentTypeError('Expected true or false.')


def learning_rate_at(epoch, args):
    """Return the learning rate for linear warmup and half-cycle cosine decay."""
    if epoch < args.warmup_epochs:
        return args.lr * epoch / args.warmup_epochs
    phase = (epoch - args.warmup_epochs) / (args.epochs - args.warmup_epochs)
    return 1e-6 + (args.lr - 1e-6) * 0.5 * (1.0 + math.cos(math.pi * phase))


def adjust_learning_rate(optimizer, epoch, args):
    lr = learning_rate_at(epoch, args)
    for group in optimizer.param_groups:
        group['lr'] = lr
    return lr
