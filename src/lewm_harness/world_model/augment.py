"""Monotone time-warp augmentation for stage-1 encoder pretraining.

Output convention: ``out[u] = interp(window, w(u))``, with linear
interpolation per channel. End knots are pinned, so ``out[0] = window[0]``
and ``out[seq_len - 1] = window[seq_len - 1]``. The warp reads only bars
inside the window that is passed in.
"""

from __future__ import annotations

import numpy as np

# Knots for the default seq_len=16 window: ends plus 3 interior knots.
_DEFAULT_SEQ_LEN = 16
_DEFAULT_KNOTS = np.array([0.0, 4.0, 8.0, 12.0, 15.0], dtype=np.float64)


def knot_positions(seq_len: int, n_knots: int = 3) -> np.ndarray:
    """End knots at 0 and ``seq_len-1``, plus ``n_knots`` interior knots."""

    if seq_len < 2:
        raise ValueError("seq_len must be at least 2")
    if n_knots < 0:
        raise ValueError("n_knots must be non-negative")
    if seq_len == _DEFAULT_SEQ_LEN and n_knots == 3:
        return _DEFAULT_KNOTS.copy()
    if n_knots == 0:
        return np.array([0.0, float(seq_len - 1)], dtype=np.float64)
    interior = np.linspace(0.0, float(seq_len - 1), n_knots + 2)[1:-1]
    return np.concatenate([[0.0], interior, [float(seq_len - 1)]])


def warp_source_positions(
    seq_len: int,
    generator: np.random.Generator,
    n_knots: int = 3,
    max_offset: float = 2.0,
    max_tries: int = 64,
) -> np.ndarray:
    """Draw a strictly increasing source map ``w(u)`` for one window.

    Interior knots get offsets drawn uniformly from ``[-max_offset, max_offset]``.
    End knots stay at offset 0. Offsets are linearly interpolated between knots.
    A draw that is not strictly increasing is discarded and redrawn.
    """

    knots = knot_positions(seq_len, n_knots)
    grid = np.arange(seq_len, dtype=np.float64)
    for _ in range(max_tries):
        offsets = np.zeros(knots.shape[0], dtype=np.float64)
        if n_knots:
            offsets[1:-1] = generator.uniform(-max_offset, max_offset, size=n_knots)
        warped = grid + np.interp(grid, knots, offsets)
        if np.all(np.diff(warped) > 0.0) and warped[0] == 0.0 and warped[-1] == float(seq_len - 1):
            return warped
    raise RuntimeError("failed to draw a strictly increasing time warp")


def time_warp(
    windows: np.ndarray,
    generator: np.random.Generator,
    n_knots: int = 3,
    max_offset: float = 2.0,
) -> np.ndarray:
    """Warp each window independently.

    ``windows`` has shape ``(batch, seq_len, channels)``. Each batch row gets
    its own offsets. ``out[u] = interp(window, w(u))`` per channel.
    """

    array = np.asarray(windows, dtype=np.float64)
    if array.ndim != 3:
        raise ValueError("windows must have shape (batch, seq_len, channels)")
    batch, seq_len, channels = array.shape
    out = np.empty_like(array)
    grid = np.arange(seq_len, dtype=np.float64)
    for row in range(batch):
        source = warp_source_positions(seq_len, generator, n_knots=n_knots, max_offset=max_offset)
        for channel in range(channels):
            out[row, :, channel] = np.interp(source, grid, array[row, :, channel])
    return out
