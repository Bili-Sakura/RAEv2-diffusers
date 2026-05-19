from .models import Stage2ModelProtocol

__all__ = ["DiTwDDTHead", "DiTwDDTHeadIG", "Stage2ModelProtocol"]


def __getattr__(name: str):
    if name in {"DiTwDDTHead", "DiTwDDTHeadIG"}:
        from _register_raev2_diffusers import register_raev2_diffusers

        register_raev2_diffusers()
        from raev2_diffusers.models.transformers import transformer_ddt as transformer_module

        return getattr(transformer_module, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
