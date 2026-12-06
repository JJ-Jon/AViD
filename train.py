#!/usr/bin/env python3
"""Compatibility entry point for the package-based AViD trainer."""

from scripts.train import build_parser, main, prepare_runtime

__all__ = ["build_parser", "main", "prepare_runtime"]


if __name__ == "__main__":
    main()
