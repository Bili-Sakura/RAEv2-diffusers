"""Stage 2 model protocol and diffusers-native transformer exports."""

from typing import Any, Protocol, runtime_checkable

from raev2_diffusers.models.transformers.transformer_ddt import DiTwDDTHead, DiTwDDTHeadIG


@runtime_checkable
class Stage2ModelProtocol(Protocol):
    def forward(self, *args: Any, **kwargs: Any) -> Any: ...

    def train(self, mode: bool = True) -> Any: ...

    def eval(self) -> Any: ...


__all__ = ["Stage2ModelProtocol", "DiTwDDTHead", "DiTwDDTHeadIG"]
