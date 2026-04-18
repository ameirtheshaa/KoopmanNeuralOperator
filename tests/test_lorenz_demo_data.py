"""Smoke-test Lorenz data generation from examples/lorenz_demo.py (no model training)."""

from lorenz_demo import generate_lorenz_data


def test_generate_lorenz_data_shape_and_normalization_keys():
    tensor_data, normalization = generate_lorenz_data(
        num_samples=4,
        time_points=80,
        dt=0.02,
        noise_level=0.0,
    )
    assert tensor_data.shape == (4, 3, 1, 80)
    assert set(normalization.keys()) == {"mean", "std"}
