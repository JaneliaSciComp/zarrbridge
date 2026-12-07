import math

import numpy as np

from zarrbridge.build.downsample import block_mean, block_mode, looks_like_labels


def _reference_block_mean(arr, factors):
    out_shape = tuple(math.ceil(s / f) for s, f in zip(arr.shape, factors))
    out = np.empty(out_shape, dtype=arr.dtype)
    for idx in np.ndindex(*out_shape):
        block = arr[tuple(slice(i * f, (i + 1) * f) for i, f in zip(idx, factors))]
        m = float(block.astype(np.float64).mean())
        out[idx] = math.floor(m + 0.5) if m >= 0 else math.ceil(m - 0.5)
    return out


def test_multi_axis_matches_independent_reference():
    rng = np.random.default_rng(0)
    arr = rng.integers(-3000, 3000, size=(8, 8, 8)).astype(np.int16)
    np.testing.assert_array_equal(block_mean(arr, (2, 2, 2)), _reference_block_mean(arr, (2, 2, 2)))
    arr = rng.integers(0, 2000, size=(5, 7, 3)).astype(np.int16)
    np.testing.assert_array_equal(block_mean(arr, (2, 2, 2)), _reference_block_mean(arr, (2, 2, 2)))
    arr4 = rng.integers(0, 60000, size=(2, 3, 7, 9)).astype(np.uint16)
    np.testing.assert_array_equal(block_mean(arr4, (1, 1, 2, 2)), _reference_block_mean(arr4, (1, 1, 2, 2)))


def test_edge_cases():
    assert block_mean(np.arange(4, dtype=np.int16).reshape(1, 1, 4), (1, 1, 2)).tolist() == [[[1, 3]]]
    assert block_mean(np.array([10, 20, 30, 40, 50], dtype=np.int16).reshape(1, 1, 5), (1, 1, 2)).tolist() == [[[15, 35, 50]]]
    assert block_mean(np.full((2, 2, 2), 32000, dtype=np.int16), (2, 2, 2)).item() == 32000
    assert block_mean(np.array([-1, -2], dtype=np.int16).reshape(1, 1, 2), (1, 1, 2)).item() == -2
    r = block_mean(np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float32).reshape(1, 1, 4), (1, 1, 2))
    np.testing.assert_allclose(r, [[[1.5, 3.5]]]) and r.dtype == np.float32
    assert block_mean(np.full((2, 2), 2**31 - 1, dtype=np.int32), (2, 2)).item() == 2**31 - 1


def _reference_block_mode(arr, factors):
    out_shape = tuple(math.ceil(s / f) for s, f in zip(arr.shape, factors))
    out = np.empty(out_shape, dtype=arr.dtype)
    for idx in np.ndindex(*out_shape):
        block = arr[tuple(slice(i * f, (i + 1) * f) for i, f in zip(idx, factors))]
        values, counts = np.unique(block, return_counts=True)
        out[idx] = values[counts.argmax()]  # np.unique sorts, so argmax takes the smallest of a tie
    return out


def test_block_mode_matches_independent_reference():
    rng = np.random.default_rng(1)
    for shape, factors in (((8, 8, 8), (2, 2, 2)), ((5, 7, 3), (2, 2, 2)), ((2, 3, 7, 9), (1, 1, 2, 2)), ((3, 9, 11), (1, 2, 2))):
        arr = rng.integers(0, 4, size=shape).astype(np.uint16)  # few ids, so windows have real majorities and ties
        out = block_mode(arr, factors)
        assert out.dtype == arr.dtype
        np.testing.assert_array_equal(out, _reference_block_mode(arr, factors))


def test_block_mode_keeps_ids_and_breaks_ties_low():
    labels = np.array([[7, 7, 500, 500], [7, 9, 500, 0]], dtype=np.uint16)
    assert block_mode(labels, (2, 2)).tolist() == [[7, 500]]  # block_mean would give 8 and 375: ids of nothing
    assert block_mode(np.array([[3, 1, 3, 1]], dtype=np.uint8), (1, 4)).item() == 1
    assert block_mode(np.array([-5, -5, 2], dtype=np.int16), (2,)).tolist() == [-5, 2]


def test_looks_like_labels():
    rng = np.random.default_rng(2)
    labels = np.zeros((2, 64, 64), dtype=np.uint16)
    labels[:, 5:30, 5:30], labels[:, 30:60, 10:50], labels[1, 40:50, 50:60] = 17, 18, 400
    assert looks_like_labels(labels)
    assert looks_like_labels((labels > 0).astype(np.uint8) * 255)  # a mask
    assert not looks_like_labels(rng.integers(0, 255, size=(2, 64, 64)).astype(np.uint8))
    noisy = (rng.normal(1000, 30, size=(64, 64))).astype(np.uint16)
    noisy[:, :40] = 0  # zero padding around an intensity image is background, not evidence of labels
    assert not looks_like_labels(noisy)
    assert not looks_like_labels(labels.astype(np.float32))
    assert not looks_like_labels(np.zeros((4, 64, 64), dtype=np.uint16))  # nothing but background: no evidence
