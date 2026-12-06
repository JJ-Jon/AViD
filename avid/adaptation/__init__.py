from .bank import VisualBank
from .gates import GateResult, select_gate

__all__ = ["VisualBank", "GateResult", "select_gate", "AdaptationTrainer"]


def __getattr__(name):
    if name == "AdaptationTrainer":
        from .trainer import AdaptationTrainer

        return AdaptationTrainer
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
