import argparse
import os
import sys

# Ensure project root is on PYTHONPATH when executed as `python scripts/...`.
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from datasets.retro_generation import RetroGenConfig, generate_retro_h5


def _parse_games(games: str) -> list[str]:
    games = games.strip()
    if games.lower() in {"", "all"}:
        try:
            try:
                import stable_retro as retro
            except Exception:  # pragma: no cover
                import retro
        except Exception as e:
            raise RuntimeError(
                "games=all requires stable-retro installed to list imported games"
            ) from e

        # retro.data.list_games() returns all known titles for the integration.
        # Filter to titles that actually have an imported ROMfile present.
        imported = []
        for game in retro.data.list_games():
            try:
                retro.data.get_romfile_path(game)
            except FileNotFoundError:
                continue
            imported.append(game)
        return imported

    return [g.strip() for g in games.split(",") if g.strip()]


def main():
    p = argparse.ArgumentParser(description="Generate Retro (stable-retro) frames into an HDF5 file for tinyworlds")
    p.add_argument(
        "--games",
        type=str,
        default="all",
        help=(
            "Comma-separated game names or 'all' (all imported ROMs only; "
            "import with: python -m retro.import <rom_dir>)"
        ),
    )
    p.add_argument("--out_h5", type=str, default=os.path.join("data", "retro_act_frames.h5"))
    p.add_argument("--height", type=int, default=64)
    p.add_argument("--width", type=int, default=64)
    p.add_argument("--fps", type=int, default=15, help="Target FPS; generator will keep one frame every ~60/fps env steps")
    p.add_argument("--frames_per_game", type=int, default=50_000)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--skip_start_frames", type=int, default=0)

    args = p.parse_args()
    games = _parse_games(args.games)
    if not games:
        raise SystemExit("No games selected. If you used --games all, import ROMs first: python -m retro.import <rom_dir>")

    cfg = RetroGenConfig(
        games=games,
        out_h5=args.out_h5,
        image_size=(args.height, args.width),
        fps=args.fps,
        frames_per_game=args.frames_per_game,
        seed=args.seed,
        skip_start_frames=args.skip_start_frames,
    )

    # Rich progress UI (spinner + progress). Falls back to plain output if rich is missing.
    try:
        from rich.console import Console
        from rich.progress import (
            BarColumn,
            Progress,
            SpinnerColumn,
            TextColumn,
            TimeElapsedColumn,
        )

        from datasets.retro_generation import append_frames_h5, iter_retro_frames

        console = Console()
        total_expected = int(len(cfg.games) * cfg.frames_per_game)
        written = 0
        skipped = []

        progress = Progress(
            SpinnerColumn(),
            TextColumn("{task.description}"),
            BarColumn(),
            TextColumn("{task.completed}/{task.total} frames"),
            TimeElapsedColumn(),
            transient=False,
            console=console,
        )

        with progress:
            task_id = progress.add_task("Generating…", total=max(1, total_expected))

            def chunks():
                nonlocal written
                for game, chunk, err in iter_retro_frames(
                    games=cfg.games,
                    image_size=cfg.image_size,
                    fps=cfg.fps,
                    frames_per_game=cfg.frames_per_game,
                    seed=cfg.seed,
                    skip_start_frames=cfg.skip_start_frames,
                ):
                    if err is not None:
                        skipped.append(game)
                        progress.update(
                            task_id,
                            description=f"Skipping {game} (missing ROM)"
                        )
                        continue
                    if chunk is None:
                        continue

                    progress.update(task_id, description=f"Game: {game}")
                    n = int(chunk.shape[0])
                    written += n
                    progress.advance(task_id, n)
                    yield chunk

            append_frames_h5(cfg.out_h5, chunks())

        if written == 0:
            try:
                if os.path.exists(cfg.out_h5):
                    os.remove(cfg.out_h5)
            except Exception:
                pass
            raise SystemExit(
                "Generated 0 frames. This usually means no ROMs were imported. "
                "Import ROMs (legally obtained) with: python -m retro.import <rom_dir>"
            )

        report = {"written_frames": written, "skipped_games": sorted(set(skipped))}
    except Exception:
        # Fallback: no rich (or rich failed). Use the library implementation without UI.
        report = generate_retro_h5(cfg)

    print(f"Wrote {report['written_frames']} frames to {cfg.out_h5}")
    if report["skipped_games"]:
        print(
            f"Skipped {len(report['skipped_games'])} game(s) due to missing ROMs. "
            "Import ROMs (legally obtained) via: python -m retro.import <rom_dir>"
        )


if __name__ == "__main__":
    main()
