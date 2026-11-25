"""Load frozen weights and configure the ReMoT readout."""

from argparse import Namespace
from math import isfinite
from pathlib import Path

import torch

from .weight_sharing import (
    collapse_identical_fusion_queries, restore_query_multiplicity,
    prune_disabled_auxiliary_heads, share_identical_frozen_slots,
)
from .init_from_dinov3 import init_from_dinov3, load_dinov3_config, load_dinov3_vit
from .remot import ReMoT
from .views import SUPPORTED_VIEWS

FORMAT = 'remot_shared_frozen_v1'


def read_checkpoint(path):
    if not path or not Path(path).expanduser().is_file():
        raise FileNotFoundError('Pass a local ReMoT checkpoint file with --resume.')
    with torch.serialization.safe_globals([Namespace]):
        return torch.load(Path(path).expanduser(), map_location='cpu', weights_only=True, mmap=True)


def configure_readout(model, auxiliary_heads):
    model.requires_grad_(False)
    if model.num_fusion_queries:
        model.cls_token_fusion.requires_grad_(True)
        model.head_fusion.requires_grad_(True)
    if hasattr(model, 'bayar_conv'):
        model.bayar_conv.requires_grad_(True)
    model.configure_auxiliary_heads(auxiliary_heads)
    return model


def validate_views(modalities, lora):
    if not isinstance(modalities, (list, tuple)) or not modalities or any(
        name not in SUPPORTED_VIEWS for name in modalities
    ) or len(set(modalities)) != len(modalities):
        raise ValueError(f'Choose distinct modalities from {SUPPORTED_VIEWS}.')
    if not lora:
        return
    if not isinstance(lora, dict) or lora.keys() - set(modalities):
        raise ValueError('LoRA adapters must belong to active input views.')
    for config in lora.values():
        targets = config['target_layers']
        if (not isinstance(targets, list) or not targets or not all(isinstance(t, str) for t in targets)
                or len(set(targets)) != len(targets)
                or set(targets) - {'qkv_proj', 'out_proj', 'fc1', 'fc2'}):
            raise ValueError('Use distinct QKV, output or FFN projections as LoRA targets.')
        alpha, dropout = config['alpha'], config['dropout']
        if (type(config['rank']) is not int or config['rank'] < 1 or type(alpha) not in (float, int)
                or not isfinite(alpha) or alpha <= 0 or type(dropout) not in (float, int)
                or not 0 <= dropout < 1):
            raise ValueError('Check the LoRA rank, alpha and dropout.')


def add_lora(model, settings):
    model.lora_config = settings or None
    if not settings:
        return
    from peft.tuners.lora.layer import Linear
    for block in model.blocks:
        for view, config in settings.items():
            slot = model.shared_slot_mapping[model.modality_names.index(view)]
            for target in config['target_layers']:
                owner = block.ffn if target in ('fc1', 'fc2') else block.attn
                projections = getattr(owner, target)
                projections[slot] = Linear(projections[slot], 'default', r=config['rank'],
                                           lora_alpha=config['alpha'], lora_dropout=config['dropout'])


def build_training_model(dinov3_path, auxiliary_heads, collapse_queries=True, checkpoint=None, *, img_size=336,
                         modalities=('rgb', 'dwt'), lora=None, share_backbone=True):
    """Initialize from local DINOv3 weights or restore the layout of a training checkpoint."""
    validate_views(modalities, lora)
    config = load_dinov3_config(dinov3_path)
    model_options = dict(
        img_size=img_size,
        head_init_scale=0.001,
        layerscale_value=config.layerscale_value,
        rope_augment_shift=config.pos_embed_shift,
        rope_augment_jitter=config.pos_embed_jitter,
        rope_augment_rescale=config.pos_embed_rescale,
    )
    if checkpoint is None:
        model = ReMoT(**model_options, modalities=modalities)
        backbone = load_dinov3_vit(dinov3_path, config)
        init_from_dinov3(model, backbone, config)
        del backbone
        configure_readout(model, auxiliary_heads)
        add_lora(model, lora)
        if share_backbone:
            share_identical_frozen_slots(model)
        prune_disabled_auxiliary_heads(model)
        if collapse_queries:
            collapse_identical_fusion_queries(model, allow_training=True)
        return model

    if not isinstance(checkpoint.get('epoch'), int) or 'optimizer' not in checkpoint:
        raise ValueError('Resume training from a numbered epoch checkpoint with optimizer state.')
    if checkpoint.get('remot_format') == FORMAT:
        model = _load_shared_weights(checkpoint, model_options, training=True)
        saved_args = checkpoint.get('args')
        saved_aux = dict(zip(model.modality_names, model.auxiliary_head_enabled))
        expected_aux = {name: len(modalities) == 1 or auxiliary_heads.get(name, False) for name in modalities}
        selected_lora = lora or None
        if (tuple(modalities) != model.modality_names or saved_aux != expected_aux
                or selected_lora != model.lora_config
                or share_backbone != getattr(saved_args, 'share_frozen_backbone', True)
                or collapse_queries != getattr(saved_args, 'collapse_symmetric_queries',
                                               bool(model._collapsed_fusion_query_count))):
            raise ValueError('Resume with the same model settings used to create the checkpoint.')
        return model

    if tuple(modalities) != ('rgb', 'dwt') or lora:
        raise ValueError('This legacy optimizer requires the original RGB/DWT readout.')
    if collapse_queries or not all(auxiliary_heads.values()):
        raise ValueError('For a legacy training resume, enable both heads and disable query collapse.')
    model = _load_original_weights(checkpoint, model_options)
    configure_readout(model, auxiliary_heads)
    if share_backbone:
        share_identical_frozen_slots(model)
    prune_disabled_auxiliary_heads(model)
    return model


def _check_architecture(checkpoint):
    saved = checkpoint.get('args')
    expected = {'model': 'MoT_ViT_L', 'n_modalities': 2, 'dwt_wavelet': 'db2',
                'fusion_mode': 'staged', 'fusion_share_slot': True, 'fusion_bidirectional': False,
                'num_fusion_queries': 2, 'fusion_split_layer': 9, 'crossmodal_window': 5,
                'crossmodal_route': 'patch'}
    if any(getattr(saved, key, value) != value for key, value in expected.items()):
        raise ValueError('Checkpoint architecture differs from the released ReMoT architecture.')


def _load_original_weights(checkpoint, model_options):
    _check_architecture(checkpoint)
    model = ReMoT(**model_options)
    model.load_state_dict(checkpoint.get('model', checkpoint), strict=True)
    return model


def _load_shared_weights(checkpoint, model_options, *, training, share_backbone=True, collapse_queries=True):
    _check_architecture(checkpoint)
    metadata = checkpoint['shared_metadata']
    mapping = tuple(metadata['slot_mapping'])
    copies = metadata.get('collapsed_fusion_original_count')
    modalities = tuple(metadata.get('modalities', ('rgb','dwt')))
    lora = metadata.get('lora')
    validate_views(modalities, lora)
    distinct = tuple(range(len(modalities)))
    groups = tuple(dict.fromkeys(mapping))
    if (len(mapping) != len(modalities) or groups != tuple(range(len(groups)))
            or copies not in (None, 2) or (copies and len(modalities) < 2)):
        raise ValueError('Unsupported ReMoT slot mapping or fusion query multiplicity.')
    state = checkpoint['model']
    if mapping != distinct and not share_backbone:
        # Recreate the original MoT slots directly from the saved physical slot.
        expanded = {}
        for key, value in state.items():
            parts = key.split('.')
            if parts[0] == 'blocks' and len(parts) >= 5 and parts[4].isdigit():
                group = int(parts[4])
                if group not in mapping:
                    raise ValueError(f'Checkpoint contains an unmapped physical slot in {key}.')
                for slot in distinct:
                    if mapping[slot] == group:
                        parts[4] = str(slot)
                        expanded['.'.join(parts)] = value
            else:
                expanded[key] = value
        state, mapping = expanded, distinct
    if copies and not collapse_queries:
        state = dict(state)
        state['cls_token_fusion'] = state['cls_token_fusion'].expand(-1, copies, -1)
        copies = None
    if lora and any(mapping.count(mapping[modalities.index(name)]) > 1 for name in lora):
        raise ValueError('Per-view LoRA adapters require independent slots.')
    model = ReMoT(**model_options, slot_mapping=mapping, modalities=modalities,
                  num_fusion_queries=1 if copies else 2)
    auxiliary = {name: f'head_{name}.weight' not in metadata['removed_auxiliary_keys']
                 for name in model.modality_names}
    configure_readout(model, auxiliary)
    prune_disabled_auxiliary_heads(model)
    if set(model.removed_auxiliary_keys) != set(metadata['removed_auxiliary_keys']):
        raise ValueError('Invalid auxiliary-head metadata.')
    model.shared_slot_mapping = mapping
    add_lora(model, lora)
    model.load_state_dict(state, strict=True)
    model.train(training)
    if copies:
        restore_query_multiplicity(model, copies, allow_training=training)
    return model


def build_evaluation_model(checkpoint, *, share_backbone=True, collapse_queries=True, img_size=None):
    """Build the saved model and strictly load its weights."""
    if img_size is None:
        img_size = getattr(checkpoint.get('args'), 'img_size', 336)
    options = {'img_size': img_size}
    if checkpoint.get('remot_format') == FORMAT:
        model = _load_shared_weights(checkpoint, options, training=False, share_backbone=share_backbone,
                                     collapse_queries=collapse_queries)
        if share_backbone and len(set(model.shared_slot_mapping)) == model.n_modalities:
            share_identical_frozen_slots(model)
    else:
        model = _load_original_weights(checkpoint, options).eval()
        configure_readout(model, {'rgb': False, 'dwt': False})
        if share_backbone:
            share_identical_frozen_slots(model)

    model.configure_auxiliary_heads({'rgb': False, 'dwt': False})
    prune_disabled_auxiliary_heads(model)
    if collapse_queries and model._collapsed_fusion_query_count is None:
        collapse_identical_fusion_queries(model)
    return model.requires_grad_(False)


def training_checkpoint(model, optimizer, epoch, args, best):
    """Store each physical backbone slot and record the logical query multiplicity."""
    metadata = {
        'slot_mapping': model.shared_slot_mapping,
        'modalities': model.modality_names,
        'lora': getattr(model, 'lora_config', None),
        'removed_auxiliary_keys': model.removed_auxiliary_keys,
    }
    if model.num_fusion_queries == 1:
        metadata['collapsed_fusion_original_count'] = model._collapsed_fusion_query_count
    return {
        'model': model.state_dict(),
        'optimizer': optimizer.state_dict(),
        'args': args,
        'epoch': epoch,
        'best_val_accuracy': best,
        'remot_format': FORMAT,
        'shared_metadata': metadata,
    }
