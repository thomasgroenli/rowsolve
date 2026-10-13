"""Shared test helpers. Device under test: $GSVK_TEST_DEVICE (default 0)."""

from __future__ import annotations

import os

import gsvk


def device_under_test() -> gsvk.Device:
    return gsvk.device(int(os.environ.get('GSVK_TEST_DEVICE', '0')))


def rel_err(got, want) -> float:
    """max |got - want| / max |want| over the entries where want is not NaN;
    inf unless got is NaN exactly where want is."""
    import math

    import numpy as np
    got, want = np.asarray(got), np.asarray(want)
    nan = np.isnan(want)
    if nan.any() or np.isnan(got).any():
        if got.shape != want.shape or not np.array_equal(np.isnan(got), nan):
            return math.inf
        got, want = got[~nan], want[~nan]
        if want.size == 0:
            return 0.0
    scale = max(float(np.abs(want).max()), 1e-30)
    return float(np.abs(got - want).max()) / scale


def transfer_lock_order(dev, violations: list):
    """Record, in ``violations``, every gsvk Device transfer started under the
    device lock (a transfer takes the transfer lock first; one started under
    the device lock can deadlock against another thread's). Reads gsvk's
    locks: a test of the client's discipline, not API."""
    import contextlib
    import traceback

    @contextlib.contextmanager
    def ctx():
        real = dev._xfer_lock

        class Checked:
            def __enter__(self):
                if dev._lock._is_owned() and not real._is_owned():
                    violations.append(''.join(traceback.format_stack(limit=8)[:-1]))
                return real.__enter__()

            def __exit__(self, *exc):
                return real.__exit__(*exc)

        dev._xfer_lock = Checked()
        try:
            yield
        finally:
            dev._xfer_lock = real
    return ctx()
