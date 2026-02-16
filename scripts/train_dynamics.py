import os
import sys

# Ensure project root is on PYTHONPATH when launched via torchrun.
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

import numpy as np
import torch
import torch.optim as optim
import argparse
import time
import json
from rich.progress import track
from einops import rearrange
import torch.nn.functional as F
from models.video_tokenizer import VideoTokenizer
from models.latent_actions import LatentActionModel
from models.dynamics import DynamicsModel
from datasets.data_utils import visualize_reconstruction, load_data_and_data_loaders
from utils.wandb_utils import (
    init_wandb, log_training_metrics, log_learning_rate, log_system_metrics, finish_wandb, log_action_distribution
)
from utils.scheduler_utils import create_cosine_scheduler
from utils.utils import (
    readable_timestamp,
    save_training_state,
    load_videotokenizer_from_checkpoint,
    load_latent_actions_from_checkpoint,
    load_dynamics_from_checkpoint,
    prepare_pipeline_run_root,
    prepare_stage_dirs,
    resolve_checkpoint_path,
    infer_run_root_from_checkpoint,
    load_training_state,
    apply_training_state,
)
from utils.config import DynamicsConfig, load_stage_config_merged
import wandb
from dataclasses import asdict
from utils.distributed import init_distributed_from_env, wrap_ddp_if_needed, unwrap_model, get_dataloader_distributed_kwargs, print_param_count_if_main, cleanup_distributed


def _get_env_flag(name: str, default: str = "0") -> bool:
    return str(os.environ.get(name, default)).lower() not in ("0", "false", "no", "off", "")


def _batch_stats(x: torch.Tensor) -> dict:
    x_det = x.detach()
    return {
        'x/min': float(x_det.min().item()),
        'x/max': float(x_det.max().item()),
        'x/mean': float(x_det.mean().item()),
        'x/std': float(x_det.std(unbiased=False).item()),
        'x/isfinite': float(torch.isfinite(x_det).all().item()),
    }

def main():
    # dynamics config merged with training_config.yaml (training takes priority), plus CLI overrides
    args: DynamicsConfig = load_stage_config_merged(DynamicsConfig, default_config_path=os.path.join(os.getcwd(), 'configs', 'dynamics.yaml'))

    resolved_ckpt_path = None
    ckpt = None
    if getattr(args, 'checkpoint', None):
        resolved_ckpt_path = resolve_checkpoint_path(args.checkpoint, 'dynamics', base_dir=os.getcwd())
        ckpt = load_training_state(resolved_ckpt_path)
    # DDP setup
    ddp = init_distributed_from_env()
    device = ddp['device']

    # run save dir if it doesn't exist (running not from full train)
    is_main = ddp['is_main']
    run_root = os.environ.get('NG_RUN_ROOT_DIR')
    if not run_root:
        inferred = infer_run_root_from_checkpoint(resolved_ckpt_path) if resolved_ckpt_path else None
        run_root = inferred or prepare_pipeline_run_root(base_cwd=os.getcwd())[0]
    if is_main:
        print(f"Dynamics Training")
        stage_dir, checkpoints_dir, visualizations_dir = prepare_stage_dirs(run_root, 'dynamics')
        print(f"Results will be saved in {stage_dir}")

    # load video tokenizer and latent action model
    if os.path.isfile(args.video_tokenizer_path):
        video_tokenizer, vq_ckpt = load_videotokenizer_from_checkpoint(args.video_tokenizer_path, device)
        video_tokenizer.eval()
        for p in video_tokenizer.parameters():
            p.requires_grad = False
    else:
        raise FileNotFoundError(f"Video tokenizer checkpoint not found at {args.video_tokenizer_path}")
    if os.path.isfile(args.latent_actions_path):
        latent_action_model, latent_action_ckpt = load_latent_actions_from_checkpoint(args.latent_actions_path, device)
        unwrap_model(latent_action_model).eval()
        for p in unwrap_model(latent_action_model).parameters():
            p.requires_grad = False
    else:
        raise FileNotFoundError(f"Latent Action Model checkpoint not found at {args.latent_actions_path}")

    # init dynamics model and optional ckpt load
    dynamics_model = DynamicsModel(
        frame_size=(args.frame_size, args.frame_size),
        patch_size=args.patch_size,
        embed_dim=args.embed_dim,
        num_heads=args.num_heads,
        hidden_dim=args.hidden_dim,
        num_blocks=args.num_blocks,
        conditioning_dim=unwrap_model(latent_action_model).action_dim,
        latent_dim=args.latent_dim,
        num_bins=args.num_bins,
        use_moe_ffn=getattr(args, 'use_moe_ffn', False),
        moe_num_experts=getattr(args, 'moe_num_experts', 4),
        moe_top_k=getattr(args, 'moe_top_k', 1),
        moe_aux_loss_weight=getattr(args, 'moe_aux_loss_weight', 0.01),
        moe_normalize_topk=getattr(args, 'moe_normalize_topk', True),
    ).to(device)
    if ckpt is not None:
        apply_training_state(ckpt, dynamics_model, strict_model=True, load_optimizer=False, load_scheduler=False, load_scaler=False, load_rng=False)

    # optional DDP, compile, param count, tf32
    print_param_count_if_main(dynamics_model, "DynamicsModel", is_main)
    if args.compile:
        video_tokenizer = torch.compile(video_tokenizer, mode="reduce-overhead", fullgraph=False, dynamic=True)
        latent_action_model = torch.compile(latent_action_model, mode="reduce-overhead", fullgraph=False, dynamic=True)
        dynamics_model = torch.compile(dynamics_model, mode="reduce-overhead", fullgraph=False, dynamic=True)
        print("Compiled all models for training.")
    dynamics_model = wrap_ddp_if_needed(dynamics_model, ddp['is_distributed'], ddp['local_rank'])
    if args.tf32:
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    # param groups to avoid weight decay on biases and norm layers
    decay = []
    no_decay = []
    for name, param in dynamics_model.named_parameters():
        if param.requires_grad:
            if len(param.shape) == 1 or name.endswith(".bias") or "norm" in name:
                no_decay.append(param)
            else:
                decay.append(param)

    # fused AdamW
    optimizer = optim.AdamW([
        {'params': decay, 'weight_decay': 0.01},
        {'params': no_decay, 'weight_decay': 0}
    ], lr=args.learning_rate, betas=(0.9, 0.999), eps=1e-8, fused=True)

    # cosine scheduler for lr warmup and AMP grad scaler
    scheduler = create_cosine_scheduler(optimizer, args.n_updates)
    scaler = torch.amp.GradScaler('cuda', enabled=bool(args.amp))

    start_step = -1
    if ckpt is not None:
        start_step = apply_training_state(
            ckpt,
            unwrap_model(dynamics_model),
            optimizer=optimizer,
            scheduler=scheduler,
            scaler=scaler,
            strict_model=False,
            load_model=False,
            load_rng=False,
        )
        if is_main and start_step >= 0:
            print(f"Resuming from checkpoint {resolved_ckpt_path} at step {start_step}")

    results = {
        'n_updates': 0,
        'dynamics_losses': [],
        'loss_vals': [],
    }

    # init wandb
    if args.use_wandb and is_main:
        run_name = f"dynamics_{readable_timestamp()}"
        init_wandb(args.wandb_project, asdict(args), run_name)
        wandb.watch(unwrap_model(dynamics_model), log="all", log_freq=args.log_interval)

    unwrap_model(dynamics_model).train()

    # Optional spike forensics (off by default)
    spike_factor = float(os.environ.get('TW_SPIKE_FACTOR', '0') or 0)
    spike_min_step = int(os.environ.get('TW_SPIKE_MIN_STEP', '500') or 500)
    save_on_spike = _get_env_flag('TW_SAVE_SPIKE_CKPT', default='1')
    abort_on_spike = _get_env_flag('TW_ABORT_ON_SPIKE', default='0')
    loss_ema = None
    ema_beta = float(os.environ.get('TW_LOSS_EMA_BETA', '0.98') or 0.98)

    # dataloader
    data_overrides = {}
    if hasattr(args, 'fps') and args.fps is not None:
        data_overrides['fps'] = args.fps
    if hasattr(args, 'preload_ratio') and args.preload_ratio is not None:
        data_overrides['preload_ratio'] = args.preload_ratio
    if hasattr(args, 'lazy_hdf5'):
        data_overrides['lazy_hdf5'] = bool(args.lazy_hdf5)
    if hasattr(args, 'hdf5_cache_chunk_size'):
        data_overrides['hdf5_cache_chunk_size'] = int(args.hdf5_cache_chunk_size)
    if hasattr(args, 'hdf5_cache_max_chunks'):
        data_overrides['hdf5_cache_max_chunks'] = int(args.hdf5_cache_max_chunks)
    _, _, training_loader, _, _ = load_data_and_data_loaders(
        dataset=args.dataset, 
        batch_size=args.batch_size, 
        num_frames=args.context_length,
        **get_dataloader_distributed_kwargs(ddp),
        **data_overrides,
    )
    train_iter = iter(training_loader)
    epoch = 0

    start_i = max(int(start_step) + 1, 0) if start_step is not None else 0
    for i in track(range(start_i, args.n_updates), description="Training", disable=not is_main):
        try:
            x, _ = next(train_iter)
        except StopIteration:
            train_iter = iter(training_loader)  # reset iterator when epoch ends
            x, _ = next(train_iter)
            epoch += 1
            sampler = getattr(training_loader, 'sampler', None)
            if ddp['is_distributed'] and hasattr(sampler, 'set_epoch'):
                sampler.set_epoch(epoch)

        x = x.to(device, non_blocking=True)  # [batch_size, seq_len, channels, height, width]
        optimizer.zero_grad(set_to_none=True)

        # get video tokens for batch
        video_tokens = video_tokenizer.tokenize(x) # [B, T, P]
        video_latents = video_tokenizer.quantizer.get_latents_from_indices(video_tokens, dim=-1) # [B, T, P, L]
        if args.use_actions:
            quantized_actions = unwrap_model(latent_action_model).encode(x)  # [B, T - 1, A]
        else:
            quantized_actions = None

        # predict masked frame latents with dynamics model (masking in dynamics model)
        with torch.amp.autocast('cuda', enabled=bool(args.amp), dtype=torch.bfloat16 if args.amp else None):
            predicted_next_logits, mask_positions, loss = unwrap_model(dynamics_model)(
                video_latents, training=True, conditioning=quantized_actions, targets=video_tokens
            )

        loss_item = float(loss.detach().float().item())
        if loss_ema is None:
            loss_ema = loss_item
        else:
            loss_ema = ema_beta * loss_ema + (1.0 - ema_beta) * loss_item

        if not np.isfinite(loss_item):
            if is_main:
                print(f"Non-finite loss at step {i}: {loss_item}")
                if args.use_wandb:
                    wandb.log({'train/nonfinite_loss': 1.0, 'train/loss': loss_item}, step=i)
                if save_on_spike:
                    try:
                        save_training_state(unwrap_model(dynamics_model), optimizer, scheduler, vars(args), checkpoints_dir, prefix='dynamics_nonfinite', step=i, scaler=scaler)
                    except Exception:
                        pass
            raise FloatingPointError(f"Non-finite loss at step {i}: {loss_item}")

        results['n_updates'] = i
        results['dynamics_losses'].append(loss.detach().cpu())
        results['loss_vals'].append(loss.detach().cpu())

        # clip grads, optimizer step, update scheduler and grad scaler
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        grad_norm = float(torch.nn.utils.clip_grad_norm_(unwrap_model(dynamics_model).parameters(), max_norm=1.0).item())

        if is_main and spike_factor and i >= spike_min_step and loss_ema is not None and loss_item > spike_factor * max(1e-12, loss_ema):
            spike_metrics = {
                'train/spike_detected': 1.0,
                'train/spike_loss': loss_item,
                'train/loss_ema': float(loss_ema),
                'train/grad_norm_preclip': float(grad_norm),
                'train/scaler_scale': float(scaler.get_scale()) if args.amp else 1.0,
                'train/epoch': float(epoch),
            }
            try:
                spike_metrics.update(_batch_stats(x))
            except Exception:
                pass
            print(f"Loss spike at step {i}: loss={loss_item} ema={loss_ema} grad_norm={grad_norm}")
            if args.use_wandb:
                wandb.log({f"train/{k}": v for k, v in spike_metrics.items()}, step=i)
            if save_on_spike:
                try:
                    save_training_state(unwrap_model(dynamics_model), optimizer, scheduler, vars(args), checkpoints_dir, prefix='dynamics_spike', step=i, scaler=scaler)
                except Exception:
                    pass
            if abort_on_spike:
                raise RuntimeError(f"Aborting on spike at step {i}: loss={loss_item} ema={loss_ema}")
        scaler.step(optimizer)
        scaler.update()
        scheduler.step()

        # wandb logging
        if args.use_wandb and is_main:
            wandb.log({
                'train/loss': loss.item(),
                'train/grad_norm_preclip': float(grad_norm),
                'train/scaler_scale': float(scaler.get_scale()) if args.amp else 1.0,
                'train/epoch': float(epoch),
            }, step=i)
            log_system_metrics(i)
            log_learning_rate(optimizer, i)
            if args.use_actions:
                action_indices = unwrap_model(latent_action_model).quantizer.get_indices_from_latents(quantized_actions)
                log_action_distribution(action_indices, i, args.n_actions)

        # save model and visualize results
        if i % args.log_interval == 0 and is_main:
            # argmax sample and detokenize dynamics logits
            predicted_next_indices = torch.argmax(predicted_next_logits, dim=-1)
            predicted_next_latents = video_tokenizer.quantizer.get_latents_from_indices(predicted_next_indices, dim=-1)
            with torch.no_grad():
                predicted_frames = video_tokenizer.decoder(predicted_next_latents[:16]) # [B, T, C, H, W]

            # convert mask_positions to patch-level mask for visualization
            B, T, P = mask_positions.shape
            patch_size = args.patch_size
            H, W = args.frame_size, args.frame_size
            pixel_mask = torch.zeros(B, T, H, W, device=mask_positions.device)
            # for each pixel patch, mask if equivalent token is masked
            for b in range(B):
                for t in range(T):
                    for p in range(P):
                        if mask_positions[b, t, p]:
                            patch_row = (p // (W // patch_size)) * patch_size
                            patch_col = (p % (W // patch_size)) * patch_size
                            pixel_mask[b, t, patch_row:patch_row+patch_size, patch_col:patch_col+patch_size] = 1 # assigning 1 to the patch in the mask of dim [1, 1, Hp, Wp]
            pixel_mask_expanded = rearrange(pixel_mask, 'b t h w -> b t 1 h w')
            masked_frames = x * (1 - pixel_mask_expanded)

            hyperparameters = args.__dict__
            save_training_state(unwrap_model(dynamics_model), optimizer, scheduler, hyperparameters, checkpoints_dir, prefix='dynamics', step=i, scaler=scaler)
            save_path = os.path.join(visualizations_dir, f'dynamics_prediction_step_{i}.png')
            visualize_reconstruction(masked_frames[:16].cpu(), predicted_frames[:16].cpu(), save_path)

            print('\n Step', i, 'Loss:', torch.mean(torch.stack(results["loss_vals"][-args.log_interval:])).item())

    # finish wandb
    if args.use_wandb and is_main:
        finish_wandb()
    cleanup_distributed(ddp['is_distributed'])

if __name__ == "__main__":
    main()
