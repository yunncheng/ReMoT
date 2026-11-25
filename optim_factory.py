# Copyright (c) Meta Platforms, Inc. and affiliates.

# All rights reserved.

# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""NAdam parameter groups for the ReMoT readout."""

from timm.optim.nadam import Nadam


def create_optimizer(args, model):
    groups = {}
    for name, parameter in model.named_parameters():
        if not parameter.requires_grad:
            continue
        if '.lora_A.' in name or '.lora_B.' in name:
            kind, weight_decay = 'adapters', 0.0
        elif name == 'cls_token_fusion':
            kind, weight_decay = 'queries', 0.0
        elif name.endswith('.bias'):
            kind, weight_decay = 'biases', 0.0
        else:
            kind, weight_decay = 'weights', args.weight_decay
        group = groups.setdefault(kind, {'params': [], 'weight_decay': weight_decay, 'lr': args.lr})
        group['params'].append(parameter)
    return Nadam(list(groups.values()), lr=args.lr, eps=1e-8)
