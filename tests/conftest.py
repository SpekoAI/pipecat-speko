#
# Copyright (c) 2026, Speko Group, Inc.
#
# SPDX-License-Identifier: BSD-2-Clause
#

"""Shared fixtures: a running mock gateway per test."""

from __future__ import annotations

import pytest

from .mock_gateway import GatewayBehaviour, MockGateway


@pytest.fixture
def behaviour() -> GatewayBehaviour:
    """Per-test gateway behaviour. Override by re-parametrising in the test."""
    return GatewayBehaviour()


@pytest.fixture
async def gateway(behaviour: GatewayBehaviour):
    """A mock Speko gateway bound to an ephemeral port."""
    server = MockGateway(behaviour)
    await server.start()
    try:
        yield server
    finally:
        await server.stop()
