"""Hypothesis strategies shared by the ops tests."""

import numpy as np
from hypothesis import strategies as st
from hypothesis.extra.numpy import arrays

# Small dimensions, including the empty and 1x1 cases.
dims = st.integers(min_value=0, max_value=6)

# Magnitudes are 0 or in [1e-100, 1e3]: products and quotients of a few
# entries then stay far from overflow (the warnings-as-errors setting never
# trips on legitimate input) and from underflow (the rounding-error bounds
# used in the tests assume none).
_magnitudes = st.floats(min_value=1e-100, max_value=1e3, width=64)
elements = st.one_of(st.just(0.0), _magnitudes, _magnitudes.map(lambda x: -x))


def vectors(n):
    return arrays(np.float64, (n,), elements=elements)


def matrices(m, n):
    return arrays(np.float64, (m, n), elements=elements)
