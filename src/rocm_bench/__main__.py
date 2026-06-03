"""Entry point for ``python -m rocm_bench``.

Delegates to the Click CLI defined in :mod:`rocm_bench.cli`.
"""

from __future__ import annotations

from rocm_bench.cli import main

if __name__ == "__main__":
    main()
