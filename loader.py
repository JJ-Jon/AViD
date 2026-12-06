"""Compatibility exports for the AViD data loader."""

from avid.data.loader import (
    ImageListWithIndex,
    build_loaders,
    image_test,
    image_train,
    limit_loaders,
)

__all__ = [
    "ImageListWithIndex",
    "build_loaders",
    "image_test",
    "image_train",
    "limit_loaders",
]
