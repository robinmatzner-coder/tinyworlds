from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Iterable, Optional

import h5py
import numpy as np


@dataclass(frozen=True)
class RetroGenConfig:
    games: list[str]
    out_h5: str
    image_size: tuple[int, int] = (64, 64)
    fps: int = 15
    frames_per_game: int = 50_000
    seed: int = 0
    skip_start_frames: int = 0


def write_frames_h5(frames: np.ndarray, out_h5: str) -> None:
    """Write frames to an HDF5 file in tinyworlds' expected format.

    frames: uint8 array of shape (N, H, W, 3)
    """
    if frames.ndim != 4 or frames.shape[-1] != 3:
        raise ValueError(f"Expected frames shape (N,H,W,3), got {frames.shape}")
    if frames.dtype != np.uint8:
        raise ValueError(f"Expected uint8 frames, got {frames.dtype}")

    os.makedirs(os.path.dirname(out_h5) or ".", exist_ok=True)
    with h5py.File(out_h5, "w") as f:
        f.create_dataset("frames", data=frames, compression="lzf")


def append_frames_h5(out_h5: str, frames_iter: Iterable[np.ndarray], *, total_frames: Optional[int] = None) -> None:
    """Append frames to an HDF5 file as a single resizable dataset 'frames'.

    Each yielded chunk must be uint8 (B,H,W,3).
    """
    os.makedirs(os.path.dirname(out_h5) or ".", exist_ok=True)
    with h5py.File(out_h5, "w") as f:
        dset = None
        n_written = 0
        for chunk in frames_iter:
            if chunk.ndim != 4 or chunk.shape[-1] != 3:
                raise ValueError(f"Expected chunk shape (B,H,W,3), got {chunk.shape}")
            if chunk.dtype != np.uint8:
                raise ValueError(f"Expected uint8 chunk, got {chunk.dtype}")

            if dset is None:
                h, w = int(chunk.shape[1]), int(chunk.shape[2])
                maxshape = (None, h, w, 3)
                # chunk along time dimension for efficient writes
                chunks = (min(1024, int(chunk.shape[0])), h, w, 3)
                dset = f.create_dataset(
                    "frames",
                    shape=(0, h, w, 3),
                    maxshape=maxshape,
                    chunks=chunks,
                    dtype=np.uint8,
                    compression="lzf",
                )

            new_n = n_written + int(chunk.shape[0])
            dset.resize((new_n, *dset.shape[1:]))
            dset[n_written:new_n] = chunk
            n_written = new_n

        if total_frames is not None and n_written != int(total_frames):
            raise ValueError(f"Wrote {n_written} frames but expected {total_frames}")


def iter_retro_frames(
    *,
    games: list[str],
    image_size: tuple[int, int],
    fps: int,
    frames_per_game: int,
    seed: int,
    skip_start_frames: int,
):
    """Yield uint8 frame chunks from stable-retro.

    This requires `stable-retro` (importable as `retro`) and legally imported ROMs.
    """
    try:
        import cv2
        try:
            import stable_retro as retro
        except Exception:  # pragma: no cover
            import retro
    except Exception as e:  # pragma: no cover
        raise RuntimeError(
            "Retro generation requires 'stable-retro' and opencv-python installed. "
            "Install stable-retro and ensure ROMs are imported."
        ) from e

    rng = np.random.default_rng(seed)
    target_h, target_w = int(image_size[0]), int(image_size[1])
    frame_skip = max(1, 60 // int(fps))

    for game in games:
        try:
            env = retro.make(game, state=retro.State.DEFAULT, render_mode="rgb_array")
        except FileNotFoundError as e:
            msg = str(e).lower()
            if "did you make sure to import the rom" in msg or "game not found" in msg:
                yield game, None, e
                continue
            raise

        obs, _info = env.reset(seed=int(rng.integers(0, 2**31 - 1)))

        # Warmup / skip intro frames
        for _ in range(int(skip_start_frames)):
            action = env.action_space.sample()
            obs, _r, terminated, truncated, _info = env.step(action)
            if terminated or truncated:
                obs, _info = env.reset()

        frames = []
        n_kept = 0
        step = 0
        try:
            while n_kept < int(frames_per_game):
                action = env.action_space.sample()
                obs, _r, terminated, truncated, _info = env.step(action)

                if step % frame_skip == 0:
                    frame = np.asarray(obs)
                    if frame.ndim == 3 and frame.shape[-1] == 3:
                        frame = cv2.resize(frame, (target_w, target_h), interpolation=cv2.INTER_AREA)
                        frames.append(frame.astype(np.uint8, copy=False))
                        n_kept += 1

                        if len(frames) >= 1024:
                            yield game, np.stack(frames, axis=0), None
                            frames.clear()

                step += 1
                if terminated or truncated:
                    obs, _info = env.reset()
        finally:
            env.close()

        if frames:
            yield game, np.stack(frames, axis=0), None


def generate_retro_h5(cfg: RetroGenConfig) -> dict:
    """Generate a single HDF5 frames file by concatenating frames from games.

    Returns a small report dict.
    """
    skipped = []
    written = 0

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
                continue
            if chunk is None:
                continue
            written += int(chunk.shape[0])
            yield chunk

    append_frames_h5(cfg.out_h5, chunks())

    if written == 0:
        # Avoid leaving behind an H5 without a 'frames' dataset.
        try:
            if os.path.exists(cfg.out_h5):
                os.remove(cfg.out_h5)
        except Exception:
            pass
        raise RuntimeError(
            "Generated 0 frames. This usually means no ROMs were imported. "
            "Import ROMs (legally obtained) with: python -m retro.import <rom_dir>"
        )

    return {"written_frames": written, "skipped_games": sorted(set(skipped))}
