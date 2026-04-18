"""Fast unit tests for spectral operators and 1D/2D dynamical nets (no full training)."""

import pytest
import torch

from dynamical_operator import DynamicalOperator


def test_spectral_operator_1d_forward_shape():
    batch, latent, spatial = 2, 8, 32
    op = DynamicalOperator.SpectralOperator1D(latent_dim=latent, fourier_modes=min(16, spatial // 2 + 1))
    x = torch.randn(batch, latent, spatial)
    y = op(x)
    assert y.shape == x.shape


def test_spectral_operator_2d_forward_shape():
    batch, latent, sx, sy = 2, 8, 16, 16
    fx = fy = 8
    op = DynamicalOperator.SpectralOperator2D(latent_dim=latent, fourier_modes_x=fx, fourier_modes_y=fy)
    x = torch.randn(batch, latent, sx, sy)
    y = op(x)
    assert y.shape == x.shape


def test_dynamical_network_1d_forward():
    time_horizon = 40
    latent_dim = 16
    enc = DynamicalOperator.EncoderNetwork(time_horizon, latent_dim)
    dec = DynamicalOperator.DecoderNetwork(time_horizon, latent_dim)
    net = DynamicalOperator.DynamicalNetwork1D(
        enc,
        dec,
        latent_dim,
        fourier_modes=2,  # spatial FFT length is 3 (features); max usable modes is 2
        iterations=2,
        use_linear=False,
        use_batch_norm=False,
    )
    x = torch.randn(4, 3, 1, time_horizon)
    pred, recon = net(x)
    # Prediction path squeezes the singleton spatial dim before the decoder.
    assert pred.shape == (4, 3, time_horizon)
    assert recon.shape == x.shape


def test_dynamical_network_2d_forward():
    time_horizon = 20
    latent_dim = 8
    enc = DynamicalOperator.EncoderNetwork(time_horizon, latent_dim)
    dec = DynamicalOperator.DecoderNetwork(time_horizon, latent_dim)
    net = DynamicalOperator.DynamicalNetwork2D(
        enc,
        dec,
        latent_dim,
        fourier_modes_x=5,
        fourier_modes_y=5,
        iterations=2,
        use_linear=False,
        use_batch_norm=False,
    )
    # Spatial axes must be large enough for the requested Fourier mode counts.
    x = torch.randn(2, 8, 8, time_horizon)
    pred, recon = net(x)
    assert pred.shape == x.shape
    assert recon.shape == x.shape


def test_encoder_decoder_linear():
    in_len, latent = 10, 4
    enc = DynamicalOperator.EncoderNetwork(in_len, latent)
    dec = DynamicalOperator.DecoderNetwork(in_len, latent)
    x = torch.randn(2, 3, 1, in_len)
    z = enc(x)
    assert z.shape == (2, 3, 1, latent)
    out = dec(z)
    assert out.shape == x.shape
