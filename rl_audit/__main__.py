"""Allow running the `rl-audit` CLI via `python -m rl_audit`."""

from __future__ import annotations

from rl_audit.cli import main

if __name__ == "__main__":
    raise SystemExit(main())
