"""Allow running the MEDUSA-HR CLI via ``python -m mass_automation``."""

import sys

from .cli import main

if __name__ == "__main__":
    sys.exit(main())
