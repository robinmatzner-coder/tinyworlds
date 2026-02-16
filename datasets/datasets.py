from torch.utils.data import Dataset
import cv2
import h5py
import os
from rich.progress import track
import numpy as np
import torch
from typing import Optional, Tuple, Union
from collections import OrderedDict

# TODO: Try pre-caching video tokens and have dataloader load video tokens instead of frames
class VideoHDF5Dataset(Dataset):
    def __init__(
        self,
        video_path: Optional[str],
        transform=None, # postnormalization
        save_path: Optional[str] = None,
        lazy_hdf5: bool = False, # if True and save_path exists, stream from disk instead of loading into RAM
        hdf5_cache_chunk_size: int = 0, # frames per cached chunk (0 disables caching)
        hdf5_cache_max_chunks: int = 2, # max number of chunks to keep per worker
        train: bool = True,
        disable_test_split: bool = True,
        num_frames: int = 4, # context length
        resize_to: Tuple[int, int] = (64, 64), 
        fps: int = 30,
        sequence_stride: Optional[int] = None, # default 60//fps
        fraction_of_dataset: float = 1.0, # fraction of valid starting indices to expose
        load_chunk_size: int = 1000, # chunk size when reading from HDF5
        load_start_index: int = 0, # skip initial frames when reading cached HDF5
        preload_ratio: Optional[float] = None, # if set, only load this ratio of cached frames
        preprocess_read_step: int = 1, # step to subsample raw video during preprocessing
        preprocess_slice: Optional[Tuple[Union[int, float], Union[int, float]]] = None, # optional slice applied to preprocessed frames; can be (start_idx, end_idx) ints or (start_ratio, end_ratio) floats in [0,1]
    ) -> None:
        self.transform = transform
        self.train = train
        self.num_frames = num_frames
        self.fps = fps
        self.frame_skip = max(1, (sequence_stride if sequence_stride is not None else max(1, 60 // fps)))
        self.fraction_of_dataset = float(fraction_of_dataset)
        self.resize_to = resize_to

        self._lazy_hdf5 = bool(lazy_hdf5)
        self._h5_path: Optional[str] = None
        self._h5_file: Optional[h5py.File] = None
        self._frames_dset = None
        self._slice_start = 0
        self._slice_end = 0
        self._hdf5_cache_chunk_size = int(hdf5_cache_chunk_size)
        self._hdf5_cache_max_chunks = int(hdf5_cache_max_chunks)
        self._hdf5_chunk_cache: "OrderedDict[int, np.ndarray]" = OrderedDict()

        if save_path and os.path.exists(save_path):
            with h5py.File(save_path, 'r') as h5_file:
                frames_dset = h5_file['frames']
                total = int(len(frames_dset))

                # Determine slice [start_index, end_index) to load.
                start_index = max(0, min(total, int(load_start_index)))
                available = max(0, total - start_index)

                if preload_ratio is None:
                    n_to_load = available
                else:
                    # Treat preload_ratio as a fraction of frames available AFTER start_index.
                    # This avoids loading 0 frames when start_index > total*preload_ratio.
                    ratio = float(preload_ratio)
                    if available > 0 and ratio > 0:
                        n_to_load = max(1, int(available * ratio))
                    else:
                        n_to_load = 0

                end_index = max(0, min(total, start_index + n_to_load))
                n_to_load = max(0, end_index - start_index)

                if self._lazy_hdf5:
                    # Stream from disk: store slice range and open file lazily per worker.
                    self._h5_path = save_path
                    self._slice_start = int(start_index)
                    self._slice_end = int(end_index)
                    self.data = None
                else:
                    self.data = []
                    for i in track(
                        range(start_index, end_index, load_chunk_size),
                        description=f"Loading {n_to_load} frames",
                    ):
                        chunk = frames_dset[i:min(i + load_chunk_size, end_index)][:]
                        self.data.extend(chunk)
                    self.data = np.asarray(self.data)
        else:
            if video_path is None:
                raise ValueError(
                    "video_path is None and save_path does not exist; "
                    "provide a valid video_path or an existing save_path."
                )
            frames = self._preprocess_video(
                video_path=video_path,
                resize_to=resize_to,
                read_step=preprocess_read_step,
                slice_spec=preprocess_slice,
            )

            if save_path:
                print(f"Saving preprocessed frames to {save_path}")
                with h5py.File(save_path, 'w') as f:
                    f.create_dataset('frames', data=frames, compression='lzf')
                # Reload into memory to ensure consistent path
                with h5py.File(save_path, 'r') as h5_file:
                    frames = h5_file['frames'][:]

            self.data = frames

        if not disable_test_split:
            # Apply split on the effective frame slice.
            total_len = self._num_frames_available()
            split_idx = int(0.9 * total_len)
            if self._lazy_hdf5:
                if train:
                    self._slice_end = self._slice_start + split_idx
                else:
                    self._slice_start = self._slice_start + split_idx
            else:
                self.data = self.data[:split_idx] if train else self.data[split_idx:]

    def __getstate__(self):
        # h5py.File objects are not picklable; drop handles when dataloader workers fork/spawn.
        state = self.__dict__.copy()
        state['_h5_file'] = None
        state['_frames_dset'] = None
        return state

    def _ensure_h5_open(self):
        if not self._lazy_hdf5:
            return
        if self._h5_path is None:
            raise RuntimeError("lazy_hdf5=True but no h5 path is set")
        if self._h5_file is None:
            # Open read-only; each worker/process opens its own handle.
            self._h5_file = h5py.File(self._h5_path, 'r')
            self._frames_dset = self._h5_file['frames']

    def _get_hdf5_chunk(self, chunk_start: int) -> np.ndarray:
        """Return cached chunk starting at absolute frame index chunk_start."""
        if self._hdf5_cache_chunk_size <= 0:
            # no caching: read exactly one chunk window
            chunk_end = min(int(chunk_start) + 1, int(self._slice_end))
            return self._frames_dset[int(chunk_start):int(chunk_end)]

        key = int(chunk_start)
        cached = self._hdf5_chunk_cache.get(key)
        if cached is not None:
            # LRU bump
            self._hdf5_chunk_cache.move_to_end(key)
            return cached

        chunk_end = min(key + int(self._hdf5_cache_chunk_size), int(self._slice_end))
        arr = self._frames_dset[key:chunk_end]

        self._hdf5_chunk_cache[key] = arr
        self._hdf5_chunk_cache.move_to_end(key)
        # Evict LRU
        max_chunks = max(0, int(self._hdf5_cache_max_chunks))
        while max_chunks and len(self._hdf5_chunk_cache) > max_chunks:
            self._hdf5_chunk_cache.popitem(last=False)
        if max_chunks == 0:
            # cache disabled by max_chunks
            self._hdf5_chunk_cache.clear()
        return arr

    def _num_frames_available(self) -> int:
        if self._lazy_hdf5:
            return max(0, int(self._slice_end) - int(self._slice_start))
        return int(len(self.data))

    def _preprocess_video(
        self,
        video_path: str,
        resize_to: Tuple[int, int],
        read_step: int = 1,
        slice_spec: Optional[Tuple[Union[int, float], Union[int, float]]] = None,
    ) -> np.ndarray:
        print(f"Preprocessing video {video_path}")
        video = cv2.VideoCapture(video_path)
        total_frames = int(video.get(cv2.CAP_PROP_FRAME_COUNT))
        frames = []

        step = max(1, int(read_step))
        for i in track(range(0, total_frames, step), description="Processing video frames"):
            video.set(cv2.CAP_PROP_POS_FRAMES, i)
            ret, frame = video.read()
            if not ret:
                break
            frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            frame = cv2.resize(frame, resize_to, interpolation=cv2.INTER_AREA)
            frames.append(frame)

        video.release()
        frames = np.array(frames)

        if slice_spec is not None and len(frames) > 0:
            start, end = slice_spec
            n = len(frames)
            if isinstance(start, float) or isinstance(end, float):
                # interpret as ratios
                s = 0 if start is None else int(n * max(0.0, min(1.0, float(start))))
                e = n if end is None else int(n * max(0.0, min(1.0, float(end))))
            else:
                s = 0 if start is None else int(start)
                e = n if end is None else int(end)
            s = max(0, min(n, s))
            e = max(s, min(n, e))
            frames = frames[s:e]

        return frames

    def __len__(self) -> int:
        n = self._num_frames_available()
        max_valid_index = int((n - (self.num_frames * self.frame_skip)) * self.fraction_of_dataset)
        return max(0, max_valid_index)

    def __getitem__(self, index: int):
        if index >= len(self):
            raise IndexError(f"Index {index} out of bounds for dataset of length {len(self)}")

        if self._lazy_hdf5:
            self._ensure_h5_open()
            base = int(self._slice_start) + int(index)
            idxs = base + (np.arange(self.num_frames, dtype=np.int64) * int(self.frame_skip))

            if self._hdf5_cache_chunk_size > 0 and self._hdf5_cache_max_chunks != 0:
                # Use contiguous chunk cache for much faster access on large files.
                frames = []
                chunk_size = int(self._hdf5_cache_chunk_size)
                for abs_idx in idxs.tolist():
                    chunk_start = (int(abs_idx) // chunk_size) * chunk_size
                    chunk = self._get_hdf5_chunk(chunk_start)
                    rel = int(abs_idx) - int(chunk_start)
                    frames.append(chunk[rel])
                frame_sequence = np.stack(frames, axis=0)
            else:
                # h5py fancy indexing expects a list/ndarray of indices
                frame_sequence = self._frames_dset[idxs.tolist()]
        else:
            frame_sequence = self.data[index:index + (self.num_frames * self.frame_skip):self.frame_skip]
        if len(frame_sequence) != self.num_frames:
            raise ValueError(f"Expected {self.num_frames} frames, got {len(frame_sequence)} frames")

        frame_sequence = frame_sequence.astype(np.float32) / 255.0

        if self.transform:
            transformed_frames = []
            for frame in frame_sequence:
                transformed_frame = self.transform(frame)
                transformed_frames.append(transformed_frame)
            frame_sequence = torch.stack(transformed_frames, dim=0)
        else:
            frame_sequence = torch.from_numpy(frame_sequence).permute(0, 3, 1, 2)

        return frame_sequence, 0

    def __del__(self):
        try:
            if self._h5_file is not None:
                self._h5_file.close()
        except Exception:
            pass

# TODO: add more datasets
class PongDataset(VideoHDF5Dataset):
    def __init__(self, video_path, transform=None, save_path=None, lazy_hdf5: bool = False, hdf5_cache_chunk_size: int = 0, hdf5_cache_max_chunks: int = 2, train=True, num_frames=1, resolution=(64, 64), fps=30, preload_ratio=1):
        super().__init__(
            video_path=video_path,
            transform=transform,
            save_path=save_path,
            lazy_hdf5=lazy_hdf5,
            hdf5_cache_chunk_size=hdf5_cache_chunk_size,
            hdf5_cache_max_chunks=hdf5_cache_max_chunks,
            train=train,
            num_frames=num_frames,
            resize_to=resolution,
            fps=fps,
            preload_ratio=preload_ratio,
            load_chunk_size=1000,
            load_start_index=0,
            preprocess_read_step=10,  # keep every 10th frame from raw
            preprocess_slice=None,
        )

class PolePositionDataset(VideoHDF5Dataset):
    def __init__(self, video_path, transform=None, save_path=None, lazy_hdf5: bool = False, hdf5_cache_chunk_size: int = 0, hdf5_cache_max_chunks: int = 2, train=True, num_frames=4, resolution=(64, 64), fps=30, preload_ratio=1):
        super().__init__(
            video_path=video_path,
            transform=transform,
            save_path=save_path,
            lazy_hdf5=lazy_hdf5,
            hdf5_cache_chunk_size=hdf5_cache_chunk_size,
            hdf5_cache_max_chunks=hdf5_cache_max_chunks,
            train=train,
            num_frames=num_frames,
            resize_to=resolution,
            fps=fps,
            preload_ratio=preload_ratio,
            sequence_stride=None,
            load_chunk_size=1000,
            load_start_index=0,
            preprocess_read_step=1,
            preprocess_slice=(1/50, 1/4),
        )

class SonicDataset(VideoHDF5Dataset):
    def __init__(self, video_path, transform=None, save_path=None, lazy_hdf5: bool = False, hdf5_cache_chunk_size: int = 0, hdf5_cache_max_chunks: int = 2, train=True, num_frames=4, resolution=(128, 128), fps=15, preload_ratio=1):
        super().__init__(
            video_path=video_path,
            transform=transform,
            save_path=save_path,
            lazy_hdf5=lazy_hdf5,
            hdf5_cache_chunk_size=hdf5_cache_chunk_size,
            hdf5_cache_max_chunks=hdf5_cache_max_chunks,
            train=train,
            num_frames=num_frames,
            resize_to=resolution,
            fps=fps,
            preload_ratio=preload_ratio,
            sequence_stride=None,
            load_chunk_size=1000,
            load_start_index=100,
            preprocess_read_step=1,
            preprocess_slice=None,
        )

class PicoDoomDataset(VideoHDF5Dataset):
    def __init__(self, video_path, transform=None, save_path=None, lazy_hdf5: bool = False, hdf5_cache_chunk_size: int = 0, hdf5_cache_max_chunks: int = 2, train=True, num_frames=4, resolution=(128, 128), fps=30, preload_ratio=0.3):
        super().__init__(
            video_path=video_path,
            transform=transform,
            save_path=save_path,
            lazy_hdf5=lazy_hdf5,
            hdf5_cache_chunk_size=hdf5_cache_chunk_size,
            hdf5_cache_max_chunks=hdf5_cache_max_chunks,
            train=train,
            num_frames=num_frames,
            resize_to=resolution,
            fps=fps,
            preload_ratio=preload_ratio,
            sequence_stride=None,
            load_chunk_size=1000,
            load_start_index=300,
            preprocess_read_step=1,
            preprocess_slice=None,
        )

class ZeldaDataset(VideoHDF5Dataset):
    def __init__(self, video_path, transform=None, save_path=None, lazy_hdf5: bool = False, hdf5_cache_chunk_size: int = 0, hdf5_cache_max_chunks: int = 2, train=True, num_frames=4, resolution=(128, 128), fps=15, preload_ratio=0.2):
        super().__init__(
            video_path=video_path,
            transform=transform,
            save_path=save_path,
            lazy_hdf5=lazy_hdf5,
            hdf5_cache_chunk_size=hdf5_cache_chunk_size,
            hdf5_cache_max_chunks=hdf5_cache_max_chunks,
            train=train,
            num_frames=num_frames,
            resize_to=resolution,
            fps=fps,
            preload_ratio=preload_ratio,
            sequence_stride=None,
            load_chunk_size=1000,
            load_start_index=1000,
            preprocess_read_step=1,
            preprocess_slice=None,
        )


class RetroActDataset(VideoHDF5Dataset):
    def __init__(
        self,
        h5_path: str,
        transform=None,
        lazy_hdf5: bool = False,
        hdf5_cache_chunk_size: int = 0,
        hdf5_cache_max_chunks: int = 2,
        train: bool = True,
        num_frames: int = 4,
        resolution: Tuple[int, int] = (64, 64),
        fps: int = 15,
        preload_ratio: float = 1.0,
    ):
        # This dataset assumes frames were already generated and saved into an HDF5 file.
        super().__init__(
            video_path=None,
            transform=transform,
            save_path=h5_path,
            lazy_hdf5=lazy_hdf5,
            hdf5_cache_chunk_size=hdf5_cache_chunk_size,
            hdf5_cache_max_chunks=hdf5_cache_max_chunks,
            train=train,
            num_frames=num_frames,
            resize_to=resolution,
            fps=fps,
            preload_ratio=preload_ratio,
            sequence_stride=None,
            load_chunk_size=1000,
            load_start_index=0,
            preprocess_read_step=1,
            preprocess_slice=None,
        )
