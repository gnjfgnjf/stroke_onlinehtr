from typing import List, Optional, Union

import hydra
from lightning import Callback
from lightning.pytorch.loggers import Logger
from omegaconf import DictConfig, ListConfig

from src.utils import pylogger

log = pylogger.RankedLogger(__name__, rank_zero_only=True)


def _instantiate_one(node, kind: str):
    """node가 DictConfig(_target_ 포함)면 instantiate, 인스턴스면 그대로 반환."""
    if node is None:
        return None
    # 이미 인스턴스인 경우
    if kind == "callback" and isinstance(node, Callback):
        return node
    if kind == "logger" and isinstance(node, Logger):
        return node

    # DictConfig로부터 instantiate
    if isinstance(node, DictConfig):
        target = node.get("_target_", None)
        if target is None:
            return None
        log.info(f"Instantiating {kind} <{target}>")
        return hydra.utils.instantiate(node)

    # 기타 타입은 무시
    return None


def instantiate_callbacks(callbacks_cfg: Optional[Union[DictConfig, ListConfig]]) -> List[Callback]:
    """Hydra config에서 안전하게 Callback 리스트를 생성."""
    callbacks: List[Callback] = []

    if not callbacks_cfg:
        log.warning("No callback configs found! Skipping..")
        return callbacks

    # DictConfig: {name: node} 형태
    if isinstance(callbacks_cfg, DictConfig):
        it = callbacks_cfg.items()
    # ListConfig: [node, node, ...] 형태
    elif isinstance(callbacks_cfg, ListConfig):
        it = enumerate(callbacks_cfg)
    else:
        raise TypeError("Callbacks config must be a DictConfig or ListConfig!")

    for _, node in it:
        cb = _instantiate_one(node, kind="callback")
        if cb is None:
            continue
        if not isinstance(cb, Callback):
            log.warning(f"Skipped non-Callback object: {type(cb)}")
            continue
        callbacks.append(cb)

    return callbacks


def instantiate_loggers(logger_cfg: Optional[Union[DictConfig, ListConfig]]) -> List[Logger]:
    """Hydra config에서 안전하게 Logger 리스트를 생성."""
    loggers: List[Logger] = []

    if not logger_cfg:
        log.warning("No logger configs found! Skipping...")
        return loggers

    if isinstance(logger_cfg, DictConfig):
        it = logger_cfg.items()
    elif isinstance(logger_cfg, ListConfig):
        it = enumerate(logger_cfg)
    else:
        raise TypeError("Logger config must be a DictConfig or ListConfig!")

    for _, node in it:
        lg = _instantiate_one(node, kind="logger")
        if lg is None:
            continue
        if not isinstance(lg, Logger):
            log.warning(f"Skipped non-Logger object: {type(lg)}")
            continue
        loggers.append(lg)

    return loggers
