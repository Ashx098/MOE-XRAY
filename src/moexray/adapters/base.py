"""Base adapter interface for MoE models."""

from abc import ABC, abstractmethod
from typing import Generator

import torch
import torch.nn as nn

from ..core.types import RoutingEvent, TraceMeta


class MoEAdapter(ABC):
    """Interface for model-specific MoE routing capture."""

    @property
    @abstractmethod
    def num_layers(self) -> int:
        """Number of MoE layers in the model."""
        ...

    @property
    @abstractmethod
    def num_experts(self) -> int:
        """Number of experts per layer."""
        ...

    @property
    @abstractmethod
    def top_k(self) -> int:
        """Number of experts selected per token."""
        ...

    @abstractmethod
    def load_model(self, model_name: str, device: str, dtype: str) -> nn.Module:
        """Load the model and return it."""
        ...

    @abstractmethod
    def install_hooks(self, model: nn.Module) -> None:
        """Install forward hooks on router modules."""
        ...

    @abstractmethod
    def remove_hooks(self) -> None:
        """Remove installed hooks."""
        ...

    @abstractmethod
    def get_events(self) -> Generator[RoutingEvent, None, None]:
        """Yield captured routing events."""
        ...

    @abstractmethod
    def get_trace_meta(self, model_name: str, prompt: str, seed: int, **gen_params) -> TraceMeta:
        """Build trace metadata."""
        ...
