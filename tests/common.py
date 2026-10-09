"""Shared test helpers. Device under test: $GSVK_TEST_DEVICE (default 0)."""

from __future__ import annotations

import os

import gsvk


def device_under_test() -> gsvk.Device:
    return gsvk.device(int(os.environ.get('GSVK_TEST_DEVICE', '0')))
