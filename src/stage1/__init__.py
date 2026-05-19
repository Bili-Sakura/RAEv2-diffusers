from .vae import Flux2VAE, QwenVAE, VAE

__all__ = ["RAE", "VAE", "Flux2VAE", "QwenVAE"]


def __getattr__(name: str):
    if name == "RAE":
        from _register_raev2_diffusers import register_raev2_diffusers

        register_raev2_diffusers()
        from raev2_diffusers.models.autoencoders.autoencoder_rae import RAEModel

        return RAEModel
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
