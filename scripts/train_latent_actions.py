import os
import sys

# Ensure project root is on PYTHONPATH when launched via torchrun.
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

import torch
import torch.optim as optim
import wandb
from rich.progress import track
from dataclasses import asdict
import numpy as np

from models.latent_actions import LatentActionModel
from datasets.data_utils import load_data_and_data_loaders, visualize_reconstruction
from utils.scheduler_utils import create_cosine_scheduler
from utils.utils import (
    readable_timestamp,
    save_training_state,
    prepare_stage_dirs,
    prepare_pipeline_run_root,
    resolve_checkpoint_path,
    infer_run_root_from_checkpoint,
    load_training_state,
    apply_training_state,
)
from utils.config import LatentActionsConfig, load_stage_config_merged
from utils.wandb_utils import init_wandb, log_system_metrics, finish_wandb, log_action_distribution, log_learning_rate
from utils.distributed import (
    init_distributed_from_env,
    wrap_ddp_if_needed,
    unwrap_model,
    get_dataloader_distributed_kwargs,
    print_param_count_if_main,
    cleanup_distributed,
)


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
    # latent actions config merged with training_config.yaml (training takes priority), plus CLI overrides
    args: LatentActionsConfig = load_stage_config_merged(
        LatentActionsConfig,
        default_config_path=os.path.join(os.getcwd(), 'configs', 'latent_actions.yaml'),
    )

    resolved_ckpt_path = None
    ckpt = None
    if getattr(args, 'checkpoint', None):
        resolved_ckpt_path = resolve_checkpoint_path(args.checkpoint, 'latent_actions', base_dir=os.getcwd())
        ckpt = load_training_state(resolved_ckpt_path)

    # DDP setup
    ddp = init_distributed_from_env()
    device = ddp['device']

    # run save dir if it doesn't exist (running not from full train)
    timestamp = readable_timestamp()
    run_root = os.environ.get('NG_RUN_ROOT_DIR')
    if not run_root:
        inferred = infer_run_root_from_checkpoint(resolved_ckpt_path) if resolved_ckpt_path else None
        run_root = inferred or prepare_pipeline_run_root(base_cwd=os.getcwd())[0]
    is_main = ddp['is_main']
    if is_main:
        print(f"Latent Actions Training")
        stage_dir, checkpoints_dir, visualizations_dir = prepare_stage_dirs(run_root, 'latent_actions')
        print(f'Results will be saved in {stage_dir}')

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
    training_data, validation_data, training_loader, validation_loader, x_train_var = load_data_and_data_loaders(
        dataset=args.dataset,
        batch_size=args.batch_size,
        num_frames=args.context_length,
        **get_dataloader_distributed_kwargs(ddp),
        **data_overrides,
    )

    # init model and optional ckpt load
    model = LatentActionModel(
        frame_size=(args.frame_size, args.frame_size),
        patch_size=args.patch_size,
        embed_dim=args.embed_dim,
        num_heads=args.num_heads,
        hidden_dim=args.hidden_dim,
        num_blocks=args.num_blocks,
        n_actions=args.n_actions,
        use_moe_ffn=getattr(args, 'use_moe_ffn', False),
        moe_num_experts=getattr(args, 'moe_num_experts', 4),
        moe_top_k=getattr(args, 'moe_top_k', 1),
        moe_aux_loss_weight=getattr(args, 'moe_aux_loss_weight', 0.01),
        moe_normalize_topk=getattr(args, 'moe_normalize_topk', True),
    ).to(device)
    if ckpt is not None:
        apply_training_state(ckpt, model, strict_model=True, load_optimizer=False, load_scheduler=False, load_scaler=False, load_rng=False)

    # optional DDP, compile, param count, tf32
    print_param_count_if_main(model, "LatentActionModel", is_main)
    if args.compile:
        model = torch.compile(model, mode="reduce-overhead", fullgraph=False, dynamic=True)
    model = wrap_ddp_if_needed(model, ddp['is_distributed'], ddp['local_rank'])
    if args.tf32:
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    # param groups to avoid weight decay on biases and norm layers
    decay = []
    no_decay = []
    for name, param in unwrap_model(model).named_parameters():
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
            unwrap_model(model),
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
        'loss_vals': [],
    }

    # init wandb
    if args.use_wandb and is_main:
        cfg = asdict(args)
        cfg.update({'timestamp': timestamp})
        run_name = f"latent_actions_{timestamp}"
        init_wandb(args.wandb_project, cfg, run_name)
        wandb.watch(unwrap_model(model), log="all", log_freq=args.log_interval)

    unwrap_model(model).train()

    # Optional spike forensics (off by default)
    spike_factor = float(os.environ.get('TW_SPIKE_FACTOR', '0') or 0)
    spike_min_step = int(os.environ.get('TW_SPIKE_MIN_STEP', '500') or 500)
    save_on_spike = _get_env_flag('TW_SAVE_SPIKE_CKPT', default='1')
    abort_on_spike = _get_env_flag('TW_ABORT_ON_SPIKE', default='0')
    loss_ema = None
    ema_beta = float(os.environ.get('TW_LOSS_EMA_BETA', '0.98') or 0.98)

    train_iter = iter(training_loader)
    epoch = 0
    start_i = max(int(start_step) + 1, 0) if start_step is not None else 0
    for i in track(range(start_i, args.n_updates), description="Training", disable=not is_main):
        try:
            (x, _) = next(train_iter)
        except StopIteration:
            train_iter = iter(training_loader)
            (x, _) = next(train_iter)
            epoch += 1
            sampler = getattr(training_loader, 'sampler', None)
            if ddp['is_distributed'] and hasattr(sampler, 'set_epoch'):
                sampler.set_epoch(epoch)

        x = x.to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)

        with torch.amp.autocast('cuda', enabled=bool(args.amp), dtype=torch.bfloat16 if args.amp else None):
            loss, pred_frames = unwrap_model(model)(x)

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
                        save_training_state(unwrap_model(model), optimizer, scheduler, vars(args), checkpoints_dir, prefix='latent_actions_nonfinite', step=i, scaler=scaler)
                    except Exception:
                        pass
            raise FloatingPointError(f"Non-finite loss at step {i}: {loss_item}")

        scaler.scale(loss).backward()

        scaler.unscale_(optimizer)
        grad_norm = float(torch.nn.utils.clip_grad_norm_(unwrap_model(model).parameters(), max_norm=1.0).item())

        if is_main and spike_factor and i >= spike_min_step and loss_ema is not None and loss_item > spike_factor * max(1e-12, loss_ema):
            spike_metrics = {
                'train/spike_detected': 1.0,
                'train/spike_loss': loss_item,
                'train/loss_ema': float(loss_ema),
                'train/grad_norm_preclip': float(grad_norm),
                'train/scaler_scale': float(scaler.get_scale()) if args.amp else 1.0,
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
                    save_training_state(unwrap_model(model), optimizer, scheduler, vars(args), checkpoints_dir, prefix='latent_actions_spike', step=i, scaler=scaler)
                except Exception:
                    pass
            if abort_on_spike:
                raise RuntimeError(f"Aborting on spike at step {i}: loss={loss_item} ema={loss_ema}")
        scaler.step(optimizer)
        scaler.update()
        scheduler.step()

        results['n_updates'] = i
        results['loss_vals'].append(loss.detach().cpu())

        if args.use_wandb and is_main:
            wandb.log({
                'train/loss': loss.item(),
                'train/grad_norm_preclip': float(grad_norm),
                'train/scaler_scale': float(scaler.get_scale()) if args.amp else 1.0,
            }, step=i)
            log_system_metrics(i)
            log_learning_rate(optimizer, i)
  
        # save model and visualize results
        if i % args.log_interval == 0 and is_main:
            with torch.no_grad():
                actions = unwrap_model(model).encoder(x)
                actions_quantized = unwrap_model(model).quantizer(actions)
                idx = unwrap_model(model).quantizer.get_indices_from_latents(actions_quantized)
                codebook_usage = idx.unique().numel() / unwrap_model(model).quantizer.codebook_size
                z_e_var = actions.var(dim=0, unbiased=False).mean().item()
                pred_frames_var = pred_frames.var(dim=0, unbiased=False).mean().item()

            if args.use_wandb:
                wandb.log({
                    "latent_actions/codebook_usage": codebook_usage,
                    "latent_actions/encoder_variance": z_e_var,
                    "latent_actions/decoder_variance": pred_frames_var,
                }, step=i)
                log_action_distribution(idx, i, args.n_actions)

            hyperparameters = vars(args)
            checkpoint_path = save_training_state(unwrap_model(model), optimizer, scheduler, hyperparameters, checkpoints_dir, prefix='latent_actions', step=i, scaler=scaler)
            save_path = os.path.join(visualizations_dir, f'reconstructions_latent_actions_step_{i}.png')
            visualize_reconstruction(x, pred_frames, save_path)
            
            print('\n Step', i, 'Loss:', loss.item(), 'Codebook Usage:', codebook_usage, 'Encoder Variance:', z_e_var, 'Decoder Variance:', pred_frames_var)

    # finish wandb
    if args.use_wandb and is_main:
        finish_wandb()
    cleanup_distributed(ddp['is_distributed'])

if __name__ == "__main__":
    main()
