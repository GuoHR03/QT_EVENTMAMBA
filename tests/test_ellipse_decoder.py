import numpy as np
import pytest

from backend.ellipse_decoder import EllipseVsaDecoder, decode_ellipse_vsa


def test_decode_ellipse_vsa_returns_five_finite_parameters():
    matrix = np.asarray(
        [[1.0, 0.0, 0.5, -0.5], [0.0, 1.0, 0.5, 0.5]],
        dtype=np.float32,
    )
    vector = np.asarray(
        [[0.9, 0.8, 0.85, 0.75, 0.1, 0.2, -0.1, 0.05]],
        dtype=np.float32,
    )

    decoded = decode_ellipse_vsa(vector, matrix)

    assert decoded.shape == (1, 5)
    assert np.isfinite(decoded).all()
    assert decoded[0, 2] >= decoded[0, 3]


def test_bessel_scale_changes_only_axes():
    matrix = np.asarray(
        [[1.0, 0.0, 0.5, -0.5], [0.0, 1.0, 0.5, 0.5]],
        dtype=np.float32,
    )
    vector = np.asarray(
        [[0.9, 0.8, 0.85, 0.75, 0.1, 0.2, -0.1, 0.05]],
        dtype=np.float32,
    )

    scale_ten = decode_ellipse_vsa(vector, matrix, bessel_scale=10.0)
    scale_five = decode_ellipse_vsa(vector, matrix, bessel_scale=5.0)

    np.testing.assert_allclose(scale_five[:, :2], scale_ten[:, :2])
    np.testing.assert_allclose(scale_five[:, 2:4], scale_ten[:, 2:4] * 2)
    np.testing.assert_allclose(scale_five[:, 4], scale_ten[:, 4])


def test_decode_ellipse_vsa_rejects_incompatible_matrix():
    with pytest.raises(ValueError, match="matrix_A"):
        decode_ellipse_vsa(
            np.ones((1, 8), dtype=np.float32),
            np.ones((2, 3), dtype=np.float32),
        )


@pytest.mark.parametrize("mode,expected", [
    ("basic", [[.0125458473, .1464722604, .2822531760, .1337895095, -.9649477601],
               [.0389774144, .0498165675, .3099620938, .1693816632, -.4412681460]]),
    ("complete", [[.0125458473, .1464722604, .3177704811, .1260961890, -.9814860225],
                  [.0389774144, .0498165675, .3468009531, .1559069902, -.4320951104]]),
])
def test_cached_decoder_matches_outputs_recorded_before_refactor(mode, expected):
    matrix = np.array([[1., 0., .5, -.5], [0., 1., .5, .5]], np.float32)
    vector = np.array([[.9, .8, .85, .75, .1, .2, -.1, .05],
                       [.7, .85, .9, .8, -.05, .08, .1, -.12]], np.float32)
    decoder = EllipseVsaDecoder(matrix, mode=mode)
    np.testing.assert_allclose(decoder.decode(vector), expected, rtol=1e-6, atol=1e-7)
    np.testing.assert_allclose(decoder.decode(vector[0]), expected[:1], rtol=1e-6, atol=1e-7)


@pytest.mark.parametrize("mode", ["basic", "complete"])
def test_pseudoinverses_are_computed_once_and_reused_for_later_frames(monkeypatch, mode):
    original_pinv = np.linalg.pinv
    calls = []

    def counted_pinv(matrix):
        calls.append(matrix.shape)
        return original_pinv(matrix)

    monkeypatch.setattr(np.linalg, "pinv", counted_pinv)
    matrix = np.random.default_rng(7).normal(size=(2, 512)).astype(np.float32)
    decoder = EllipseVsaDecoder(matrix, mode=mode)
    assert calls == [(2, 512), (512, 3)]
    for _ in range(5):
        result = decoder.decode(np.ones((1, 1024), np.float32) * .2)
        assert np.isfinite(result).all()
    assert len(calls) == 2


def test_model_matrix_changes_cannot_invalidate_an_existing_decoder():
    matrix = np.random.default_rng(7).normal(size=(2, 16)).astype(np.float32)
    vector = np.ones((1, 32), np.float32) * .2
    decoder = EllipseVsaDecoder(matrix)
    expected = decoder.decode(vector)
    matrix[:] = np.nan
    np.testing.assert_array_equal(decoder.decode(vector), expected)


def test_model_specific_decoders_do_not_share_matrices_or_scales():
    matrix = np.random.default_rng(7).normal(size=(2, 16)).astype(np.float32)
    vector = np.ones((1, 32), np.float32) * .2
    first = EllipseVsaDecoder(matrix, bessel_scale=4)
    second = EllipseVsaDecoder(matrix * .7, bessel_scale=7, mode="complete")
    expected = first.decode(vector)
    assert not np.allclose(expected, second.decode(vector))
    np.testing.assert_array_equal(first.decode(vector), expected)


@pytest.mark.parametrize("vector", [np.zeros((1, 31)), np.zeros((1, 40)),
                                    np.full((1, 32), np.nan)])
def test_cached_decoder_keeps_input_shape_and_finiteness_checks(vector):
    decoder = EllipseVsaDecoder(np.ones((2, 16), np.float32))
    with pytest.raises(ValueError):
        decoder.decode(vector)
