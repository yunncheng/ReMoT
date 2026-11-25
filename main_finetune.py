# Copyright (c) Meta Platforms, Inc. and affiliates.

# All rights reserved.

# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Train or evaluate the released ReMoT model."""

import argparse
import csv
from copy import deepcopy
import json
import random
from pathlib import Path
from statistics import mean

import numpy as np
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel
import yaml
from torch.utils.data import ConcatDataset, DataLoader, DistributedSampler

from data.datasets import GenerativeImageDataset
from engine_finetune import classification_metrics, evaluate, predict_scores, train_one_epoch
from models.build import build_evaluation_model, build_training_model, read_checkpoint, training_checkpoint, validate_views
from optim_factory import create_optimizer
from utils import capture_rng_state, gather_objects, init_device, learning_rate_at, rank, restore_rng_state, str2bool, world_size

CONFIG_DIR = Path(__file__).resolve().parent / 'configs'
METRICS = ('accuracy', 'real_accuracy', 'fake_accuracy', 'avg precision',
           'f1_score', 'fnr', 'balanced_accuracy')


def read_yaml(path):
    with Path(path).expanduser().open(encoding='utf-8') as source:
        config = yaml.safe_load(source)
    if not isinstance(config, dict):
        raise ValueError(f'Expected a YAML mapping in {path}.')
    return config


def merge_config(defaults, overrides, prefix=''):
    """Apply partial YAML overrides, including individual model settings."""
    if not isinstance(overrides, dict):
        raise ValueError(f'Expected a mapping for {prefix.rstrip(".") or "config"}.')
    merged = defaults.copy()
    for key, value in overrides.items():
        if prefix == 'model.' and key == 'modalities':
            merged[key] = value
            continue
        if key not in defaults:
            raise ValueError(f'Unknown config field: {prefix}{key}. See configs/remot.yaml.')
        if isinstance(defaults[key], dict):
            value = merge_config(defaults[key], value, f'{prefix}{key}.')
        merged[key] = value
    return merged


def parse_modalities(views):
    if not isinstance(views, dict) or not views:
        raise ValueError('model.modalities must map each active input name to its settings.')
    auxiliary, adapters = {}, {}
    for name, settings in views.items():
        if not isinstance(settings, dict) or settings.keys() - {'backbone', 'auxiliary_head', 'lora'}:
            raise ValueError(f'Invalid settings for modality {name}.')
        mode = settings.get('backbone', 'frozen')
        if mode not in ('frozen', 'lora'):
            raise ValueError(f'{name}.backbone must be frozen or lora.')
        auxiliary[name] = settings.get('auxiliary_head', False)
        if type(auxiliary[name]) is not bool:
            raise ValueError(f'{name}.auxiliary_head must be boolean.')
        if mode == 'lora':
            defaults = {'rank': 8, 'alpha': 16, 'dropout': 0.0, 'target_layers': ['qkv_proj', 'out_proj']}
            adapters[name] = merge_config(defaults, settings.get('lora', {}), f'{name}.lora.')
        elif 'lora' in settings:
            raise ValueError(f'Set {name}.backbone to lora to use adapter options.')
    validate_views(tuple(views), adapters)
    return tuple(views), auxiliary, adapters


class ConfigOverride(argparse.Action):
    """Keep all command-line edits in order, including the short flag aliases."""

    def __call__(self, parser, namespace, values, option_string=None):
        key = option_string[2:]
        if key == 'set':
            key, sep, values = values.partition('=')
            if not sep or not key:
                parser.error('--set expects section.field=value')
        if namespace.overrides is None:
            namespace.overrides = []
        namespace.overrides.append((key, values))


def apply_override(config, path, raw):
    parts = path.split('.')
    if not all(parts):
        raise ValueError(f'Invalid configuration path: {path}')
    node = config
    for part in parts[:-1]:
        child = node.get(part)
        if child is None:
            child = node[part] = {}
        if not isinstance(child, dict):
            raise ValueError(f'Cannot set a nested field under {part} in {path}.')
        node = child
    name = parts[-1]
    if isinstance(node.get(name), bool) or name == 'auxiliary_head':
        try:
            value = str2bool(raw)
        except argparse.ArgumentTypeError as exc:
            raise ValueError(f'{path} requires a boolean.') from exc
    elif name in ('dinov3_path', 'device', 'path'):
        value = raw
    elif name in ('resume', 'output_dir'):
        value = None if raw in ('null', '~') else raw
    else:
        value = yaml.safe_load(raw)
    node[name] = value


def parse_args(argv=None):
    default_config = CONFIG_DIR / 'remot.yaml'
    defaults = read_yaml(default_config)
    command = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    command.add_argument('--config', default=str(default_config))
    command.add_argument('--data_config', default=str(CONFIG_DIR / 'data.yaml'))
    command.add_argument('--val_dataset', choices=['val'], help=argparse.SUPPRESS)
    command.add_argument('--local-rank', '--local_rank', type=int, help=argparse.SUPPRESS)
    command.add_argument('--set', dest='overrides', action=ConfigOverride, metavar='SECTION.FIELD=VALUE',
                         help='Override a YAML field; use data.* for data.yaml. Repeat for additional fields.')
    aliases = {}
    for section, fields in defaults.items():
        for name in fields:
            aliases.setdefault(name, []).append(f'{section}.{name}')
    for name in aliases:
        options = {'nargs': '?', 'const': 'true'} if name == 'eval' else {}
        command.add_argument(f'--{name}', dest='overrides', action=ConfigOverride, metavar='VALUE', **options)
    args = command.parse_args(argv)
    try:
        path = Path(args.config).expanduser().resolve()
        config = merge_config(defaults, {} if path == default_config else read_yaml(path))
        data = read_yaml(args.data_config)
        # Copy nested defaults before changing individual leaves.
        combined = deepcopy(dict(config, data=data))
        for name, value in args.overrides or ():
            for target in aliases.get(name, [name]):
                apply_override(combined, target, value)
        args.data = combined.pop('data')
        if not isinstance(args.data, dict) or args.data.keys() - {'train', 'val', 'eval'}:
            raise ValueError('Use data.train, data.val or data.eval for dataset fields.')
        for entry in args.data.values():
            if entry is not None and (not isinstance(entry, dict) or entry.keys() - {'path', 'folder_names', 'subsets'}):
                raise ValueError('Dataset entries support path, folder_names and subsets.')
        config = merge_config(defaults, combined)
        for section in ('run', 'model', 'training'):
            vars(args).update(config[section])
        if not isinstance(args.eval, bool):
            raise ValueError('run.eval must be boolean.')
        if args.eval:
            vars(args).update(config['evaluation'])
        for name in ('resume', 'output_dir'):
            if getattr(args, name) is not None and not isinstance(getattr(args, name), str):
                raise ValueError(f'run.{name} must be a path or null.')
        args.output_dir = args.output_dir or ('output/eval' if args.eval else 'output/remot')
        if not all(type(value) is bool for value in (args.share_frozen_backbone, args.collapse_symmetric_queries, args.save_ckpt)):
            raise ValueError('Sharing, query collapse and checkpoint saving require boolean values.')
        if type(args.img_size) is not int or args.img_size <= 0 or args.img_size % 16:
            raise ValueError('model.img_size must be a positive multiple of 16.')
        args.modalities, args.auxiliary_heads, args.lora = parse_modalities(args.modalities)
        for name in ('lr', 'weight_decay', 'cls_weight_fake'):
            value = float(getattr(args, name))
            if not np.isfinite(value):
                raise ValueError(f'{name} must be finite.')
            setattr(args, name, value)
        if any(type(getattr(args, name)) is not int for name in (
                'batch_size', 'epochs', 'warmup_epochs', 'num_workers', 'seed', 'update_freq')):
            raise ValueError('Batch size, epoch counts, worker count, seed and update frequency must be integers.')
        if args.batch_size < 1 or args.num_workers < 0:
            raise ValueError('Use a positive batch size and a nonnegative worker count.')
        if not args.eval and (not 0 <= args.warmup_epochs <= args.epochs or args.epochs < 1
                              or args.update_freq < 1 or args.cls_weight_fake <= 0
                              or args.lr <= 0 or args.weight_decay < 0):
            raise ValueError('Check the training values for epochs, warmup, update frequency and optimizer.')
    except (ValueError, TypeError, yaml.YAMLError) as exc:
        command.error(str(exc))
    del args.overrides
    return args


def build_subsets(entry, is_train=False, *, discover=False, img_size=336, modalities=('rgb', 'dwt')):
    if not isinstance(entry, dict) or not isinstance(entry.get('path'), str) or not entry['path'].strip():
        raise ValueError('Set the dataset path to a nonempty directory name.')
    root = Path(entry['path']).expanduser()
    folders = entry.get('folder_names', ('0_real', '1_fake'))
    if not isinstance(folders, (tuple, list)) or len(folders) != 2:
        raise ValueError('folder_names must be a pair in real, fake order.')
    real, fake = folders
    selection = entry.get('subsets')
    if selection is not None and not isinstance(selection, list):
        raise ValueError('subsets must be a list of relative paths or subset mappings.')
    seen = set()
    for subset in selection or ['.']:
        options = subset if isinstance(subset, dict) else {'path': subset}
        if (not isinstance(options.get('path'), str) or not options['path'].strip()
                or options.keys() - {'path', 'real', 'fake'}):
            raise ValueError(f'Invalid subset entry: {subset!r}')
        name = options['path']
        real_name, fake_name = options.get('real', real), options.get('fake', fake)
        for folder in (real_name, fake_name):
            if folder is not None and (not isinstance(folder, str) or '/' in folder or '\\' in folder):
                raise ValueError('Use a class folder name or null for an absent class.')
        key = ((root / name).resolve(), real_name, fake_name)
        if key in seen:
            raise ValueError(f'Duplicate dataset subset: {name}')
        seen.add(key)
        dataset = GenerativeImageDataset(
            root / name, is_train=is_train, resolution=img_size, modalities=modalities,
            real_folder_name=real_name, fake_folder_name=fake_name,
        )
        if discover and not selection:
            yield from dataset.evaluation_groups((real, fake))
        else:
            yield name if name != '.' else root.name, dataset


def make_loader(dataset, args, device, *, training=False):
    processes = world_size()
    if training:
        sampler = DistributedSampler(dataset, num_replicas=processes, rank=rank(), seed=args.seed,
                                     drop_last=True)
    else:
        # Contiguous, unpadded shards concatenate back into the original sample order.
        sampler = range(len(dataset) * rank() // processes, len(dataset) * (rank() + 1) // processes)
    # CUDA collectives and forked DataLoader workers can deadlock.
    context = 'spawn' if device.type == 'cuda' and processes > 1 and args.num_workers > 0 else None
    return DataLoader(dataset, batch_size=args.batch_size, sampler=sampler,
                      num_workers=args.num_workers, pin_memory=device.type == 'cuda',
                      drop_last=training, multiprocessing_context=context)


def subset_average(rows):
    averages = []
    for values in zip(*(row[1:] for row in rows)):
        available = [value for value in values if value is not None]
        averages.append(mean(available) if available else None)
    return ['Average', *averages]


def run_eval(args, data, device):
    model = build_evaluation_model(read_checkpoint(args.resume),
                                   share_backbone=args.share_frozen_backbone, collapse_queries=args.collapse_symmetric_queries,
                                   img_size=args.img_size).to(device)
    rows = []
    for name, dataset in build_subsets(data['eval'], discover=True, img_size=args.img_size, modalities=model.modality_names):
        metrics = evaluate(make_loader(dataset, args, device), model, device)
        if rank() == 0:
            print(f'{name}: Acc {metrics["accuracy"]:.4f}, BAcc {metrics["balanced_accuracy"]:.4f}')
        rows.append([name, *(metrics[key] for key in METRICS)])

    if rank() != 0:
        return
    rows.append(subset_average(rows))
    root = Path(data['eval']['path'])
    group = '_'.join(filter(None, (root.parent.name, root.name))) or 'eval'
    result = Path(args.output_dir) / f'{Path(args.resume).name}_{group}.csv'
    with result.open('w', newline='', encoding='utf-8') as output:
        writer = csv.writer(output)
        writer.writerow([f'{args.resume} model testing on...'])
        writer.writerow(['testset', *METRICS])
        writer.writerows([name, *('N/A' if value is None else value for value in values)]
                         for name, *values in rows)
    print(f'Average over {len(rows) - 1} subsets: BAcc {rows[-1][-1]:.4f}. Saved {result}')


def validate_epoch(loader, groups, model, device, epoch, output_dir):
    # A single sequential pass preserves batching and gives exact pooled metrics.
    labels, scores = predict_scores(loader, model, device)
    overall = classification_metrics(labels, scores)
    if rank() != 0:
        return overall
    rows = []
    start = 0
    for name, dataset in groups:
        end = start + len(dataset)
        metrics = classification_metrics(labels[start:end], scores[start:end])
        rows.append([name, *(metrics[key] for key in METRICS)])
        start = end
    rows.append(subset_average(rows))
    rows.append(['Overall', *(overall[key] for key in METRICS)])
    with (Path(output_dir) / f'validation-{epoch}.csv').open('w', newline='', encoding='utf-8') as output:
        writer = csv.writer(output)
        writer.writerow(['testset', *METRICS])
        for name, *values in rows:
            writer.writerow([name, *('N/A' if v is None else v for v in values)])
            print(f'Validation [{epoch}] {name}: Acc {values[0]:.4f}, BAcc {values[-1]:.4f}')
    return overall


def run_train(args, data, device):
    train_data = ConcatDataset([dataset for _, dataset in build_subsets(
        data['train'], is_train=True, img_size=args.img_size, modalities=args.modalities)])
    train_loader = make_loader(train_data, args, device, training=True)
    if not len(train_loader):
        raise ValueError('Reduce --batch_size so the training set can form a complete batch.')
    val_loader = None
    val_entry = data.get('val') or {}
    if val_entry.get('path') not in (None, '', '<VAL_PATH>'):
        val_groups = list(build_subsets(val_entry, discover=True, img_size=args.img_size,
                                        modalities=args.modalities))
        val_data = ConcatDataset([dataset for _, dataset in val_groups])
        val_loader = make_loader(val_data, args, device)
    elif args.val_dataset:
        raise ValueError('Fill val.path in the data YAML to enable validation.')

    checkpoint = read_checkpoint(args.resume) if args.resume else None
    model = build_training_model(args.dinov3_path, args.auxiliary_heads,
                                 args.collapse_symmetric_queries, checkpoint, img_size=args.img_size,
                                 share_backbone=args.share_frozen_backbone, modalities=args.modalities, lora=args.lora).to(device)
    train_model = model
    if world_size() > 1:
        train_model = DistributedDataParallel(model, device_ids=[device.index] if device.type == 'cuda' else None,
                                              broadcast_buffers=False)
    optimizer = create_optimizer(args, model)
    start_epoch, best = 0, -1.0
    if checkpoint is not None:
        optimizer.load_state_dict(checkpoint['optimizer'])
        start_epoch, best = checkpoint['epoch'] + 1, checkpoint.get('best_val_accuracy', -1.0)
        if 'rng_by_rank' in checkpoint:
            states = checkpoint['rng_by_rank']
            if len(states) != world_size():
                raise ValueError('Resume with the same number of processes as the training checkpoint.')
            restore_rng_state(states[rank()], device)
        elif 'rng_state' in checkpoint:
            if world_size() != 1:
                raise ValueError('Resume this single-process checkpoint with one process.')
            restore_rng_state(checkpoint['rng_state'], device)
        del checkpoint
    if rank() == 0:
        processes = world_size()
        batch = args.batch_size * args.update_freq * processes
        print(f'Trainable parameters: {sum(p.numel() for p in model.parameters() if p.requires_grad):,}')
        print(f'Effective batch size: {batch} (per process: {args.batch_size}, '
              f'processes: {processes}, accumulation: {args.update_freq})')
        if start_epoch < args.epochs:
            print(f'Learning rate: {learning_rate_at(start_epoch, args):.8g} at first update '
                  f'(base: {args.lr:.8g})')
    criterion = torch.nn.CrossEntropyLoss(weight=torch.tensor([1.0, args.cls_weight_fake], device=device))
    for epoch in range(start_epoch, args.epochs):
        train_loader.sampler.set_epoch(epoch)
        stats = train_one_epoch(train_model, criterion, train_loader, optimizer, device, epoch, args)
        stats['epoch'] = epoch
        improved = False
        if val_loader is not None:
            metrics = validate_epoch(val_loader, val_groups, model, device, epoch, args.output_dir)
            stats.update(val_accuracy=metrics['accuracy'], val_balanced_accuracy=metrics['balanced_accuracy'])
            improved = metrics['accuracy'] > best
            best = max(best, metrics['accuracy'])
        if rank() == 0:
            print(json.dumps(stats))
        if args.save_ckpt:
            states = gather_objects(capture_rng_state(device))
            if rank() != 0:
                continue
            state = training_checkpoint(model, optimizer, epoch, args, best)
            if world_size() == 1:
                state['rng_state'] = states[0]
            else:
                state['rng_by_rank'] = states
            torch.save(state, Path(args.output_dir) / f'checkpoint-{epoch}.pth')
            if improved:
                torch.save(state, Path(args.output_dir) / 'checkpoint-best.pth')


def main():
    args = parse_args()
    device = init_device(args.device)
    try:
        seed = args.seed + rank()
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        data = args.data
        if rank() == 0:
            Path(args.output_dir).mkdir(parents=True, exist_ok=True)
        if args.eval:
            run_eval(args, data, device)
        else:
            run_train(args, data, device)
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


if __name__ == '__main__':
    main()
