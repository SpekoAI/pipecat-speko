#
# Copyright (c) 2026, Speko Group, Inc.
#
# SPDX-License-Identifier: BSD-2-Clause
#

"""Source-checkout wrapper for the packaged foundational example.

The implementation lives in ``pipecat_speko.examples.foundational`` so it is
also present after installing a wheel. Keeping this file as a wrapper preserves
the familiar source-checkout command without maintaining two copies.
"""

from pipecat_speko.examples.foundational import bot, main, run_bot

__all__ = ["bot", "main", "run_bot"]


if __name__ == "__main__":
    main()
