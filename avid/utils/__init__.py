"""Utility namespace with lazy imports for lightweight queue tools."""

from .config import Config, load_config

__all__ = [
    "Config", "load_config", "create_logger", "build_param_groups",
    "lr_scheduler", "op_copy", "set_seed", "preserve_rng_state",
]


def __getattr__(name):
    if name == "create_logger":
        from .logging import create_logger
        return create_logger
    if name in {"build_param_groups", "lr_scheduler", "op_copy"}:
        from .optimization import build_param_groups, lr_scheduler, op_copy
        return {
            "build_param_groups": build_param_groups,
            "lr_scheduler": lr_scheduler,
            "op_copy": op_copy,
        }[name]
    if name in {"set_seed", "preserve_rng_state"}:
        from .reproducibility import preserve_rng_state, set_seed
        return {"set_seed": set_seed, "preserve_rng_state": preserve_rng_state}[name]
    raise AttributeError(name)
