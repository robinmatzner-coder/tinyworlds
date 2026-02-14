import os
import sys

# Ensure project root is on PYTHONPATH when launched via torchrun.
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

import torch
import torch.optim as optim
import wandb
from tqdm import tqdm
from dataclasses import asdict

from models.latent_actions import LatentActionModel
from datasets.data_utils import load_data_and_data_loaders, visualize_reconstruction
from utils.scheduler_utils import create_cosine_scheduler
from utils.utils import readable_timestamp, save_training_state, prepare_stage_dirs, prepare_pipeline_run_root
from utils.config import LatentActionsConfig, load_stage_config_merged
from utils.utils import load_latent_actions_from_checkpoint
from utils.wandb_utils import init_wandb, log_system_metrics, finish_wandb, log_action_distribution, log_learning_rate
from utils.distributed import (
    init_distributed_from_env,
    wrap_ddp_if_needed,
    unwrap_model,
    get_dataloader_distributed_kwargs,
    print_param_count_if_main,
    cleanup_distributed,
)


def main():
    # latent actions config merged with training_config.yaml (training takes priority), plus CLI overrides
    args: LatentActionsConfig = load_stage_config_merged(
        LatentActionsConfig,
        default_config_path=os.path.join(os.getcwd(), 'configs', 'latent_actions.yaml'),
    )

    # DDP setup
    ddp = init_distributed_from_env()
    device = ddp['device']

    # run save dir if it doesn't exist (running not from full train)
    timestamp = readable_timestamp()
    run_root = os.environ.get('NG_RUN_ROOT_DIR')
    if not run_root:
        run_root, _ = prepare_pipeline_run_root(base_cwd=os.getcwd())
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
    if args.checkpoint:
        model, _ = load_latent_actions_from_checkpoint(args.checkpoint, device, model)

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

    train_iter = iter(training_loader)
    epoch = 0
    for i in tqdm(range(args.n_updates), disable=not is_main):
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

        scaler.scale(loss).backward()

        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(unwrap_model(model).parameters(), max_norm=1.0)
        scaler.step(optimizer)
        scaler.update()
        scheduler.step()

        results['n_updates'] = i
        results['loss_vals'].append(loss.detach().cpu())

        if args.use_wandb and is_main:
            wandb.log({
                'train/loss': loss.item(),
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
            checkpoint_path = save_training_state(unwrap_model(model), optimizer, None, hyperparameters, checkpoints_dir, prefix='latent_actions', step=i)
            save_path = os.path.join(visualizations_dir, f'reconstructions_latent_actions_step_{i}.png')
            visualize_reconstruction(x, pred_frames, save_path)
            
            print('\n Step', i, 'Loss:', loss.item(), 'Codebook Usage:', codebook_usage, 'Encoder Variance:', z_e_var, 'Decoder Variance:', pred_frames_var)

    # finish wandb
    if args.use_wandb and is_main:
        finish_wandb()
    cleanup_distributed(ddp['is_distributed'])

if __name__ == "__main__":
    main()
