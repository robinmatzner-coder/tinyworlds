import os
import sys

# Ensure project root is on PYTHONPATH when launched via torchrun.
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from models.video_tokenizer import VideoTokenizer
from datasets.data_utils import visualize_reconstruction, load_data_and_data_loaders
from utils.scheduler_utils import create_cosine_scheduler
from rich.progress import track
import json
import wandb
import torch.nn.functional as F
from typing import Optional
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
from utils.config import VideoTokenizerConfig, load_stage_config_merged
from utils.wandb_utils import init_wandb, log_training_metrics, log_system_metrics, log_learning_rate, finish_wandb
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


def _model_param_finiteness(model: nn.Module) -> dict:
    nonfinite_params = 0
    total_params = 0
    max_abs = 0.0
    with torch.no_grad():
        for p in model.parameters():
            if p is None:
                continue
            total_params += 1
            pdata = p.detach()
            if not torch.isfinite(pdata).all():
                nonfinite_params += 1
            max_abs = max(max_abs, float(pdata.abs().max().item()))
    return {
        'params/nonfinite_count': float(nonfinite_params),
        'params/total_tensors': float(total_params),
        'params/max_abs': float(max_abs),
    }


def main():
    # vidtokenizer config merged with training_config.yaml (training takes priority), plus CLI overrides
    args: VideoTokenizerConfig = load_stage_config_merged(VideoTokenizerConfig, default_config_path=os.path.join(os.getcwd(), 'configs', 'video_tokenizer.yaml'))

    resolved_ckpt_path = None
    ckpt = None
    if getattr(args, 'checkpoint', None):
        resolved_ckpt_path = resolve_checkpoint_path(args.checkpoint, 'video_tokenizer', base_dir=os.getcwd())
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
        print(f"Video Tokenizer Training")
        stage_dir, checkpoints_dir, visualizations_dir = prepare_stage_dirs(run_root, 'video_tokenizer')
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
    model = VideoTokenizer(
        frame_size=(args.frame_size, args.frame_size), 
        patch_size=args.patch_size,
        embed_dim=args.embed_dim,
        num_heads=args.num_heads,
        hidden_dim=args.hidden_dim,
        num_blocks=args.num_blocks,
        latent_dim=args.latent_dim,
        num_bins=args.num_bins,
        use_moe_ffn=getattr(args, 'use_moe_ffn', False),
        moe_num_experts=getattr(args, 'moe_num_experts', 4),
        moe_top_k=getattr(args, 'moe_top_k', 1),
        moe_aux_loss_weight=getattr(args, 'moe_aux_loss_weight', 0.01),
        moe_normalize_topk=getattr(args, 'moe_normalize_topk', True),
    ).to(device)
    if ckpt is not None:
        # Load weights before optional compile/DDP wrapping.
        apply_training_state(ckpt, model, strict_model=True, load_optimizer=False, load_scheduler=False, load_scaler=False, load_rng=False)

    # optional DDP, compile, param count, tf32
    print_param_count_if_main(model, "VideoTokenizer", is_main)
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
        # Restore optimizer/scheduler/scaler and step counter.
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
        run_name = f"video_tokenizer_{timestamp}"
        init_wandb(args.wandb_project, cfg, run_name)
        wandb.watch(unwrap_model(model), log="all", log_freq=args.log_interval)

    unwrap_model(model).train()

    # Optional spike forensics (off by default)
    spike_factor = float(os.environ.get('TW_SPIKE_FACTOR', '0') or 0)
    spike_min_step = int(os.environ.get('TW_SPIKE_MIN_STEP', '500') or 500)
    save_on_spike = _get_env_flag('TW_SAVE_SPIKE_CKPT', default='1')
    abort_on_spike = _get_env_flag('TW_ABORT_ON_SPIKE', default='0')
    check_params_on_spike = _get_env_flag('TW_CHECK_PARAMS_ON_SPIKE', default='1')
    loss_ema: Optional[float] = None
    ema_beta = float(os.environ.get('TW_LOSS_EMA_BETA', '0.98') or 0.98)

    train_iter = iter(training_loader)
    epoch = 0
    start_i = max(int(start_step) + 1, 0) if start_step is not None else 0
    for i in track(range(start_i, args.n_updates), description="Training", disable=not is_main):
        try:
            (x, _) = next(train_iter)
        except StopIteration:
            train_iter = iter(training_loader)  # reset iterator when epoch ends
            (x, _) = next(train_iter)
            epoch += 1
            sampler = getattr(training_loader, 'sampler', None)
            if ddp['is_distributed'] and hasattr(sampler, 'set_epoch'):
                sampler.set_epoch(epoch)

        x = x.to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)

        # forward + loss under autocast
        with torch.amp.autocast('cuda', enabled=bool(args.amp), dtype=torch.bfloat16 if args.amp else None):
            loss, x_hat = unwrap_model(model)(x)

        loss_item = float(loss.detach().float().item())
        if loss_ema is None:
            loss_ema = loss_item
        else:
            loss_ema = ema_beta * loss_ema + (1.0 - ema_beta) * loss_item

        # Early catch for non-finite loss
        if not np.isfinite(loss_item):
            if is_main:
                print(f"Non-finite loss at step {i}: {loss_item}")
                if args.use_wandb:
                    wandb.log({'train/nonfinite_loss': 1.0, 'train/loss': loss_item}, step=i)
                if save_on_spike:
                    try:
                        save_training_state(unwrap_model(model), optimizer, scheduler, args.__dict__, checkpoints_dir, prefix='video_tokenizer_nonfinite', step=i, scaler=scaler)
                    except Exception:
                        pass
            raise FloatingPointError(f"Non-finite loss at step {i}: {loss_item}")

        # backward with amp scaler
        scaler.scale(loss).backward()

        # clip grads, optimizerstep, update scheduler and grad scaler
        scaler.unscale_(optimizer)
        grad_norm = float(torch.nn.utils.clip_grad_norm_(unwrap_model(model).parameters(), max_norm=1.0).item())

        # Optional spike detection (requires TW_SPIKE_FACTOR > 0)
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
            if check_params_on_spike:
                try:
                    spike_metrics.update(_model_param_finiteness(unwrap_model(model)))
                except Exception:
                    pass

            print(f"Loss spike at step {i}: loss={loss_item} ema={loss_ema} grad_norm={grad_norm}")
            if args.use_wandb:
                wandb.log({f"train/{k}": v for k, v in spike_metrics.items()}, step=i)
            if save_on_spike:
                try:
                    save_training_state(unwrap_model(model), optimizer, scheduler, args.__dict__, checkpoints_dir, prefix='video_tokenizer_spike', step=i, scaler=scaler)
                except Exception:
                    pass
            if abort_on_spike:
                raise RuntimeError(f"Aborting on spike at step {i}: loss={loss_item} ema={loss_ema}")
        scaler.step(optimizer)
        scaler.update()
        scheduler.step()

        results["loss_vals"].append(loss.cpu().detach())
        results["n_updates"] = i

        # wandb logging
        if args.use_wandb and is_main:
            metrics = {
                'loss': loss.item(),
                'learning_rate': scheduler.get_last_lr()[0],
                'grad_norm_preclip': float(grad_norm),
                'scaler_scale': float(scaler.get_scale()) if args.amp else 1.0,
                'epoch': float(epoch),
            }
            if getattr(args, 'use_moe_ffn', False):
                try:
                    metrics['recon_loss'] = float(unwrap_model(model).last_recon_loss.item())
                    metrics['moe/aux_loss'] = float(unwrap_model(model).last_moe_aux_loss.item())
                except Exception:
                    pass
            log_training_metrics(i, metrics, prefix='train')
            log_system_metrics(i)
            log_learning_rate(optimizer, i)

        # save model and visualize results
        if i % args.log_interval == 0 and is_main:
            if args.use_wandb:
                with torch.no_grad():
                    indices = unwrap_model(model).tokenize(x)
                    unique_codes = torch.unique(indices).numel()
                    wandb.log({'train/codebook_usage': unique_codes / unwrap_model(model).codebook_size}, step=i)

                    # MoE router diagnostics (average over blocks)
                    if getattr(args, 'use_moe_ffn', False):
                        try:
                            enc_blocks = unwrap_model(model).encoder.transformer.blocks
                            dec_blocks = unwrap_model(model).decoder.transformer.blocks
                            blocks = list(enc_blocks) + list(dec_blocks)
                            loads = []
                            imps = []
                            ents = []
                            for b in blocks:
                                ffn = getattr(b, 'ffn', None)
                                if ffn is None:
                                    continue
                                if getattr(ffn, 'last_load', None) is not None:
                                    loads.append(ffn.last_load.float().detach())
                                if getattr(ffn, 'last_importance', None) is not None:
                                    imps.append(ffn.last_importance.float().detach())
                                if getattr(ffn, 'last_gate_entropy', None) is not None:
                                    ents.append(ffn.last_gate_entropy.float().detach())

                            if loads:
                                load_mean = torch.stack(loads).mean(dim=0)
                                wandb.log({
                                    'moe/load_mean': float(load_mean.mean().item()),
                                    'moe/load_std': float(load_mean.std(unbiased=False).item()),
                                    'moe/load_max': float(load_mean.max().item()),
                                }, step=i)
                            if imps:
                                imp_mean = torch.stack(imps).mean(dim=0)
                                wandb.log({
                                    'moe/importance_mean': float(imp_mean.mean().item()),
                                    'moe/importance_std': float(imp_mean.std(unbiased=False).item()),
                                    'moe/importance_max': float(imp_mean.max().item()),
                                }, step=i)
                            if ents:
                                wandb.log({'moe/router_entropy': float(torch.stack(ents).mean().item())}, step=i)
                        except Exception:
                            pass

            hyperparameters = args.__dict__
            save_training_state(unwrap_model(model), optimizer, scheduler, hyperparameters, checkpoints_dir, prefix='video_tokenizer', step=i, scaler=scaler)
            x_hat_vis = x_hat.detach().cpu()
            x_vis = x.detach().cpu()
            save_path = os.path.join(visualizations_dir, f'video_tokenizer_recon_step_{i}.png')
            visualize_reconstruction(x_vis[:16], x_hat_vis[:16], save_path)
            
            mean_loss = torch.mean(torch.stack(results["loss_vals"][-args.log_interval:])).item()
            if getattr(args, 'use_moe_ffn', False) and hasattr(unwrap_model(model), 'last_recon_loss'):
                try:
                    print(
                        '\n Step', i,
                        'Loss:', mean_loss,
                        'Recon:', float(unwrap_model(model).last_recon_loss.item()),
                        'MoE_aux:', float(unwrap_model(model).last_moe_aux_loss.item()),
                    )
                except Exception:
                    print('\n Step', i, 'Loss:', mean_loss)
            else:
                print('\n Step', i, 'Loss:', mean_loss)

    # finish wandb
    if args.use_wandb and is_main:
        finish_wandb()
    cleanup_distributed(ddp['is_distributed'])

if __name__ == "__main__":
    main()