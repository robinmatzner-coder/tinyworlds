import os
import sys

# Ensure project root is on PYTHONPATH when launched from scripts/.
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

import glob

from utils.utils import (
    run_command,
    find_latest_checkpoint,
    prepare_pipeline_run_root,
    infer_run_root_from_checkpoint,
)
from utils.config import TrainingConfig, load_config

DEFAULT_TRAINING_CONFIG = os.path.join(os.getcwd(), 'configs', 'training.yaml')


def _newest_results_run_root(base_dir: str) -> str | None:
    results_dir = os.path.join(base_dir, 'results')
    if not os.path.isdir(results_dir):
        return None
    candidates = [
        os.path.join(results_dir, d)
        for d in os.listdir(results_dir)
        if os.path.isdir(os.path.join(results_dir, d))
    ]
    # Prefer runs that actually contain checkpoints
    def has_ckpts(run_root: str) -> bool:
        pats = [
            os.path.join(run_root, '**', 'checkpoints', '**', '*.pth'),
            os.path.join(run_root, '**', 'checkpoints', '**', '*.pt'),
        ]
        return any(glob.glob(p, recursive=True) for p in pats)

    candidates_with_ckpts = [c for c in candidates if has_ckpts(c)]
    if candidates_with_ckpts:
        return max(candidates_with_ckpts, key=lambda p: os.path.getctime(p))
    if candidates:
        return max(candidates, key=lambda p: os.path.getctime(p))
    return None


def _infer_run_root_from_spec(base_dir: str, spec: str) -> str | None:
    if not spec:
        return None
    s = str(spec).strip()
    if s.lower() in ('latest', 'auto', 'last'):
        return _newest_results_run_root(base_dir)

    if os.path.isfile(s):
        return infer_run_root_from_checkpoint(s)

    if os.path.isdir(s):
        # If the user points at a run root or any dir containing checkpoints,
        # infer from the newest checkpoint file found within it.
        files = glob.glob(os.path.join(s, '**', '*.pth'), recursive=True) + glob.glob(os.path.join(s, '**', '*.pt'), recursive=True)
        files = [p for p in files if os.path.splitext(p)[1] in ('.pt', '.pth')]
        if files:
            newest = max(files, key=lambda p: os.path.getctime(p))
            return infer_run_root_from_checkpoint(newest)

        # If it looks like a run root but empty, use it directly.
        if os.path.isdir(os.path.join(s, 'video_tokenizer')) or os.path.isdir(os.path.join(s, 'dynamics')):
            return s
    return None


def _stage_checkpoint_dir(run_root: str, stage_name: str) -> str:
    return os.path.join(run_root, stage_name, 'checkpoints')


def _has_any_checkpoint(checkpoints_dir: str) -> bool:
    return bool(
        glob.glob(os.path.join(checkpoints_dir, '**', '*.pth'), recursive=True)
        or glob.glob(os.path.join(checkpoints_dir, '**', '*.pt'), recursive=True)
    )

def main():
    # load training config
    argv = sys.argv
    try:
        idx = argv.index('--config')
        training_cfg_path = argv[idx + 1] if idx + 1 < len(argv) else DEFAULT_TRAINING_CONFIG
    except ValueError:
        print(f"No training config path provided, using default: {DEFAULT_TRAINING_CONFIG}")
        training_cfg_path = DEFAULT_TRAINING_CONFIG

    train_config: TrainingConfig = load_config(TrainingConfig, default_config_path=training_cfg_path)
    print(f"Using training config: {train_config}")
    # torchrun if distributed, else python
    if train_config.distributed:
        launcher = [
            "torchrun",
            "--nproc_per_node", str(train_config.nproc_per_node),
        ]
        if train_config.standalone:
            launcher += ["--standalone"]
    else:
        launcher = [sys.executable]

    # top-level run root and export so child processes can use it
    resume_spec = getattr(train_config, 'checkpoint', None)
    if resume_spec:
        inferred_run_root = _infer_run_root_from_spec(os.getcwd(), resume_spec)
        if inferred_run_root is None:
            # Fall back to creating a new run root if inference fails
            run_root, _ = prepare_pipeline_run_root(base_cwd=os.getcwd())
        else:
            run_root = inferred_run_root
        os.environ['NG_RUN_ROOT_DIR'] = run_root
        print(f"Resuming pipeline in run_root={run_root} (checkpoint={resume_spec})")
    else:
        run_root, _ = prepare_pipeline_run_root(base_cwd=os.getcwd())
        os.environ['NG_RUN_ROOT_DIR'] = run_root

    if train_config.run_video_tokenizer:
        v_cmd = launcher + [
            "scripts/train_video_tokenizer.py",
            "--config", train_config.video_tokenizer_config,
            "--training_config", training_cfg_path,
        ]
        if resume_spec:
            ckpt_dir = _stage_checkpoint_dir(run_root, 'video_tokenizer')
            if _has_any_checkpoint(ckpt_dir):
                v_cmd.append(f"checkpoint={ckpt_dir}")
            else:
                # If run_root is inferred but tokenizer has no ckpts, start fresh
                pass
        if not run_command(v_cmd, "Video Tokenizer Training"):
            return

    if train_config.run_latent_actions:
        latent_actions_cmd = launcher + [
            "scripts/train_latent_actions.py",
            "--config", train_config.latent_actions_config,
            "--training_config", training_cfg_path,
        ]
        if resume_spec:
            ckpt_dir = _stage_checkpoint_dir(run_root, 'latent_actions')
            if _has_any_checkpoint(ckpt_dir):
                latent_actions_cmd.append(f"checkpoint={ckpt_dir}")
        if not run_command(latent_actions_cmd, "Latent Actions Training"):
            return

    # need to get above checkpoints and pass in to dynamics
    # Prefer consistent checkpoints within this run_root (if any); fallback is handled internally.
    video_tokenizer_checkpoint = find_latest_checkpoint(".", "video_tokenizer", run_root_dir=run_root, stage_name='video_tokenizer')
    latent_actions_checkpoint = find_latest_checkpoint(".", "latent_actions", run_root_dir=run_root, stage_name='latent_actions')

    if train_config.run_dynamics:
        dyn_cmd = launcher + [
            "scripts/train_dynamics.py",
            "--config", train_config.dynamics_config,
            "--training_config", training_cfg_path,
            f"video_tokenizer_path={video_tokenizer_checkpoint}",
            f"latent_actions_path={latent_actions_checkpoint}",
        ]
        if resume_spec:
            ckpt_dir = _stage_checkpoint_dir(run_root, 'dynamics')
            if _has_any_checkpoint(ckpt_dir):
                dyn_cmd.append(f"checkpoint={ckpt_dir}")
        if not run_command(dyn_cmd, "Dynamics Model Training"):
            return

    dynamics_checkpoint = find_latest_checkpoint(".", "dynamics", run_root_dir=run_root, stage_name='dynamics')
    print("\n📁 Results Summary:")
    print(f"Run root: {run_root}")
    print(f"Video Tokenizer: {video_tokenizer_checkpoint}")
    print(f"Latent Actions: {latent_actions_checkpoint}")
    print(f"Dynamics Model: {dynamics_checkpoint}")


if __name__ == "__main__":
    main() 