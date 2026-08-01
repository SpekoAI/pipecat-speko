#
# Copyright (c) 2026, Speko Group, Inc.
#
# SPDX-License-Identifier: BSD-2-Clause
#

"""The documented example must survive wheel installation."""

from __future__ import annotations

import runpy
import subprocess
import sys
import tomllib
import types
from pathlib import Path

from pipecat_speko.examples import foundational

ROOT = Path(__file__).parents[1]


def test_packaged_example_import_keeps_daily_lazy():
    code = """
import sys
from pipecat_speko.examples import foundational
assert foundational.daily_params.__module__ == foundational.__name__
assert 'pipecat.transports.daily.transport' not in sys.modules
"""
    subprocess.run(
        [sys.executable, "-c", code],
        cwd=ROOT,
        check=True,
        capture_output=True,
        text=True,
    )


def test_console_entrypoint_is_declared():
    config = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))

    assert config["project"]["scripts"]["pipecat-speko-foundational"] == (
        "pipecat_speko.examples.foundational:main"
    )


def test_source_example_wraps_packaged_implementation():
    source_example = ROOT / "examples" / "foundational.py"
    namespace = runpy.run_path(str(source_example), run_name="source_example")

    assert namespace["bot"] is foundational.bot
    assert namespace["main"] is foundational.main


def test_console_main_registers_bot_for_pipecat_discovery(monkeypatch):
    observed = []
    fake_runner = types.ModuleType("pipecat.runner.run")

    def fake_main():
        observed.append(getattr(sys.modules["__main__"], "bot", None))

    fake_runner.main = fake_main
    monkeypatch.setitem(sys.modules, "pipecat.runner.run", fake_runner)
    monkeypatch.delattr(sys.modules["__main__"], "bot", raising=False)

    foundational.main()

    assert observed == [foundational.bot]
