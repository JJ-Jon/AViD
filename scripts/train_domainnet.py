#!/usr/bin/env python3
"""DomainNet126 entry point using the shared adaptation trainer."""

import sys

from train import main


if __name__ == "__main__":
    if "--config" not in sys.argv and "-c" not in sys.argv:
        sys.argv.extend(["--config", "configs/domainnet126_dinov3.yaml"])
    main()

