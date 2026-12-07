"""Block-mean downsampling (port of mrc-ng-server downsample.py, generalised to N axes).
factors are in the same axis order as the array shape."""
from __future__ import annotations

import numpy as np


def _sum_and_count(arr: np.ndarray, factor: int, axis: int) -> tuple[np.ndarray, np.ndarray]:
    n = arr.shape[axis]
    indices = np.arange(0, n, factor)
    summed = np.add.reduceat(arr, indices, axis=axis)
    counts = np.diff(np.append(indices, n))
    shape = [1] * arr.ndim
    shape[axis] = len(counts)
    return summed, counts.reshape(shape)


def block_mean(arr: np.ndarray, factors: tuple[int, ...]) -> np.ndarray:
    """Mean of each block, as one division at the end (no per-axis intermediate rounding).
    Integers round half away from zero and clip to the dtype; the trailing short block divides by its real count."""
    src_dtype = arr.dtype
    floating = np.issubdtype(src_dtype, np.floating)
    # ponytail: int32 accumulator holds int16 inputs up to prod(factors) ~ 65000; per-step factors are 1 or 2.
    # Widen to int64 for 32-bit integer inputs.
    if floating:
        acc = arr.astype(np.float64)
    elif src_dtype.itemsize >= 4:
        acc = arr.astype(np.int64)
    else:
        acc = arr.astype(np.int32)
    divisor: np.ndarray | int = 1
    for axis, factor in enumerate(factors):
        if factor == 1:
            continue
        acc, counts = _sum_and_count(acc, factor, axis)
        divisor = divisor * counts
    result = acc / divisor
    if floating:
        return result.astype(src_dtype)
    rounded = np.where(result >= 0, np.floor(result + 0.5), np.ceil(result - 0.5))
    info = np.iinfo(src_dtype)
    return np.clip(rounded, info.min, info.max).astype(src_dtype)


def block_mode(arr: np.ndarray, factors: tuple[int, ...]) -> np.ndarray:
    """Most frequent value of each block: the downsample for label data, where a mean invents ids that no
    object has. Ties go to the smallest value. A short trailing block is padded by repeating its edge, which
    is exact for a factor of 2 (the lone value is counted twice) and overweights the edge for larger factors."""
    pad = [(0, -n % f) for n, f in zip(arr.shape, factors)]
    if any(p[1] for p in pad):
        arr = np.pad(arr, pad, mode="edge")
    out_shape = tuple(n // f for n, f in zip(arr.shape, factors))
    n = arr.ndim
    # (o0, f0, o1, f1, ...) -> (o0, o1, ..., f0, f1, ...) -> one sorted row of window values per output voxel
    split = arr.reshape([d for o, f in zip(out_shape, factors) for d in (o, f)])
    win = np.sort(split.transpose(*range(0, 2 * n, 2), *range(1, 2 * n, 2)).reshape(-1, int(np.prod(factors))), axis=1)
    best = win[:, 0].copy()
    run = np.ones(len(win), dtype=np.uint32)
    best_run = run.copy()
    for i in range(1, win.shape[1]):  # the longest run of equal values in a sorted row is its mode
        run = np.where(win[:, i] == win[:, i - 1], run + 1, 1).astype(np.uint32)
        longer = run > best_run
        best[longer] = win[longer, i]
        best_run[longer] = run[longer]
    return best.reshape(out_shape)


LABEL_SAME_FRACTION = 0.9
LABEL_MIN_PAIRS = 64


def looks_like_labels(sample: np.ndarray) -> bool:
    """True for integer data whose neighbours along the last axis, away from the most common value (the
    background), are almost always identical: objects of one id each, not intensities.
    ponytail: a neighbour-equality heuristic. Label images of touching objects under ~10 px across read as
    intensities, and a flat low-bit-depth image reads as labels (where mode and mean nearly agree anyway).
    `build.method` / `--method` overrides it; add a per-glob setting if one file type keeps guessing wrong."""
    if not np.issubdtype(sample.dtype, np.integer) or sample.size == 0:
        return False
    values, counts = np.unique(sample, return_counts=True)
    background = values[counts.argmax()]
    a, b = sample[..., :-1], sample[..., 1:]
    foreground = (a != background) & (b != background)
    pairs = int(foreground.sum())
    return pairs >= LABEL_MIN_PAIRS and float((a[foreground] == b[foreground]).mean()) >= LABEL_SAME_FRACTION
