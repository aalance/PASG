"""Low-level entropy-coding and replay helpers.

Everything here operates on a frozen channel-autoregressive codec (TCM, or any
model exposing ``cc_mean_transforms`` / ``cc_scale_transforms`` /
``lrp_transforms``). No weights are changed.
"""
from __future__ import annotations

import torch
import torch.nn as nn


# ----------------------------------------------------------------------------
# Channel-autoregressive slice model (works for TCM and other slice backbones)
# ----------------------------------------------------------------------------

def _quantize_entropy_tensor(base_model: nn.Module, x: torch.Tensor) -> torch.Tensor:
    fn = getattr(base_model, "_quantize_entropy_tensor", None)
    return fn(x) if fn is not None else x


def _stabilize_mu_scale(base_model: nn.Module, mu: torch.Tensor, scale: torch.Tensor):
    fn = getattr(base_model, "_stabilize_mu_scale", None)
    if fn is not None:
        return fn(mu, scale)
    return mu, scale.clamp_min(1e-9)


def predict_slice_params(
    base_model: nn.Module,
    latent_means: torch.Tensor,
    latent_scales: torch.Tensor,
    y_hat_slices: list[torch.Tensor],
    slice_index: int,
    y_shape: tuple[int, int],
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Predict the Gaussian (mu, scale) of one channel slice from its context.

    ``y_hat_slices`` holds the (replayed) previous slices. Returns
    ``(mean_support, mu, scale)``; ``mean_support`` is reused by the latent
    residual prediction (LRP) of the same slice.
    """
    support = y_hat_slices if base_model.max_support_slices < 0 else y_hat_slices[: base_model.max_support_slices]
    mean_support = torch.cat([latent_means] + support, dim=1)
    atten_mean = getattr(base_model, "atten_mean", None)
    if atten_mean is not None:
        mean_support = atten_mean[slice_index](mean_support)
    mu = base_model.cc_mean_transforms[slice_index](mean_support)[:, :, : y_shape[0], : y_shape[1]]

    scale_support = torch.cat([latent_scales] + support, dim=1)
    atten_scale = getattr(base_model, "atten_scale", None)
    if atten_scale is not None:
        scale_support = atten_scale[slice_index](scale_support)
    scale = base_model.cc_scale_transforms[slice_index](scale_support)[:, :, : y_shape[0], : y_shape[1]]
    mu, scale = _stabilize_mu_scale(base_model, mu, scale)
    return mean_support, mu, scale


def apply_lrp(base_model: nn.Module, mean_support: torch.Tensor, pre_lrp_slice: torch.Tensor, slice_index: int) -> torch.Tensor:
    """Apply the codec's latent residual prediction to one (replayed) slice."""
    lrp = base_model.lrp_transforms[slice_index](torch.cat([mean_support, pre_lrp_slice], dim=1))
    lrp = _quantize_entropy_tensor(base_model, 0.5 * torch.tanh(lrp))
    return _quantize_entropy_tensor(base_model, pre_lrp_slice + lrp)


# ----------------------------------------------------------------------------
# rANS helpers (CompressAI backend)
# ----------------------------------------------------------------------------

def gaussian_tables(base_model: nn.Module) -> tuple[list, list[int], list[int]]:
    """Integer CDF tables of the codec's Gaussian conditional."""
    gc = base_model.gaussian_conditional
    return (
        gc.quantized_cdf.tolist(),
        gc.cdf_length.reshape(-1).int().tolist(),
        gc.offset.reshape(-1).int().tolist(),
    )


def masked_values(tensor: torch.Tensor, mask: torch.Tensor) -> list[int]:
    """Flatten the entries of ``tensor`` selected by a ``[1,1,H,W]`` mask."""
    return tensor[mask.expand_as(tensor)].reshape(-1).int().tolist()


def encode_symbols(symbols: list[int], indexes: list[int], cdf, cdf_lengths, offsets) -> bytes:
    """Encode one group as an independently flushed rANS stream."""
    if not symbols:
        return b""
    from compressai.ans import BufferedRansEncoder

    encoder = BufferedRansEncoder()
    encoder.encode_with_indexes(symbols, indexes, cdf, cdf_lengths, offsets)
    return encoder.flush()


def decode_symbols(stream: bytes, indexes: list[int], cdf, cdf_lengths, offsets) -> torch.Tensor:
    """Decode one group's rANS stream. Returns an empty tensor for an empty stream."""
    if not indexes or not stream:
        return torch.empty(0)
    from compressai.ans import RansDecoder

    decoder = RansDecoder()
    decoder.set_stream(stream)
    return torch.tensor(decoder.decode_stream(indexes, cdf, cdf_lengths, offsets))


# ----------------------------------------------------------------------------
# Replay: committed symbols keep their decoded value, everything else the mean
# ----------------------------------------------------------------------------

def replay_fill(mu: torch.Tensor, stored: torch.Tensor | None, available: torch.Tensor | None) -> torch.Tensor:
    """Build the replay tensor of one slice.

    Positions in ``available`` take their committed value from ``stored``; all
    other positions take the predicted conditional mean ``mu`` (mean-fill).
    """
    if stored is None or available is None:
        return mu
    out = mu.clone()
    mask = available.expand_as(out)
    out[mask] = stored[mask]
    return out
