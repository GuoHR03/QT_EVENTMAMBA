"""NumPy decoders matching Pointnet-eye's basic and complete VSA training."""
import numpy as np


class EllipseVsaDecoder:
    """Own one model's fixed encoding matrix and its two decoding inverses."""

    def __init__(self, matrix_a, bessel_scale=4.0, mode="basic"):
        matrix = np.array(matrix_a, dtype=np.float32, copy=True)
        if matrix.ndim != 2 or matrix.shape[0] != 2 or matrix.shape[1] == 0:
            raise ValueError(f"matrix_A must have shape (2, D), got {matrix.shape}")
        if mode not in ("basic", "complete"):
            raise ValueError(f"Unknown VSA decoding mode: {mode}")
        if not np.isfinite(bessel_scale) or bessel_scale <= 0:
            raise ValueError("bessel_scale must be finite and positive")
        if not np.isfinite(matrix).all():
            raise ValueError("VSA matrix must be finite")
        self._mode = mode
        self._bessel_scale = bessel_scale
        self._matrix = matrix
        self._position_inverse = np.linalg.pinv(matrix)
        x, y = matrix
        design = np.stack((x*x, 2*x*y, y*y), axis=1)
        self._shape_inverse = np.linalg.pinv(design).T
        # Keep model-owned caches independent of later caller mutations.
        for array in (self._matrix, self._position_inverse, self._shape_inverse):
            array.setflags(write=False)

    def decode(self, predict_vector):
        vector = np.asarray(predict_vector, dtype=np.float32)
        if vector.ndim == 1:
            vector = vector[None]
        if vector.ndim != 2 or vector.shape[1] % 2:
            raise ValueError(f"Ellipse VSA output must be [B, 2D], got {vector.shape}")
        matrix = self._matrix
        if matrix.shape != (2, vector.shape[1] // 2):
            raise ValueError(f"matrix_A must have shape (2, {vector.shape[1] // 2}), got {matrix.shape}")
        if not np.isfinite(vector).all():
            raise ValueError("VSA output must be finite")
        mode, bessel_scale = self._mode, self._bessel_scale
        real, imag = np.split(vector, 2, axis=1)
        magnitude = np.hypot(real, imag)
        position = np.arctan2(imag, real) @ self._position_inverse
        x, y = matrix
        inverse = self._shape_inverse
        if mode == "basic":
            z = np.maximum(1 - np.clip(magnitude, 0, 1), np.float32(1e-8))
            inverse_j0 = 2 * np.sqrt(z) * (1 + .125*z + (47.0/1152.0)*z*z)
            coefficients = ((inverse_j0 / bessel_scale)**2) @ inverse
            return _parameters(position, coefficients, bessel_scale, complete=False)
        observed = np.maximum(1 - magnitude, 0)
        fourth = np.zeros_like(observed)
        for iteration in range(4):
            coefficients = np.maximum(observed - fourth, 0) @ inverse
            parameters = _parameters(position, coefficients, bessel_scale, complete=True)
            if iteration == 3:
                return parameters
            a, b, angle = (parameters[:, i:i+1] for i in (2, 3, 4))
            q1 = np.cos(angle)*x + np.sin(angle)*y
            q2 = np.cos(angle)*y - np.sin(angle)*x
            z_squared = bessel_scale**2 * (a*a*q1*q1 + b*b*q2*q2)
            directional = bessel_scale**2 * (a*a*q1*q1 - b*b*q2*q2)
            ratio = b / np.maximum(a, np.finfo(np.float32).eps)
            gamma = (1 - ratio) / (1 + ratio)
            fourth = -z_squared*z_squared/64 + gamma*z_squared*directional/96


def decode_ellipse_vsa(predict_vector, matrix_a, bessel_scale=4.0, mode="basic"):
    """One-shot decoding; runtime predictors retain an EllipseVsaDecoder."""
    return EllipseVsaDecoder(matrix_a, bessel_scale=bessel_scale, mode=mode).decode(predict_vector)


def _parameters(position, coefficients, bessel_scale, complete):
    m11, m12, m22 = coefficients.T
    trace = (m11 + m22) * .5
    radius = np.sqrt(np.maximum(((m11-m22)*.5)**2 + m12*m12, 1e-12))
    small = np.maximum(trace - radius, 1e-8)
    large = np.maximum(trace + radius, 1e-8)
    if complete:
        scale = 1 + np.clip(small/large, 0, 1)
        ratio = np.clip(2*np.sqrt(scale)*np.cos(np.arccos(-1/np.sqrt(scale))/3) - 1, 0, 1)
        a = np.sqrt(8*large*(1+ratio)/(bessel_scale**2*(1+3*ratio)))
        b = a*ratio
    else:
        a, b = np.sqrt(large), np.sqrt(small)
    angle = .5*np.arctan2(2*m12, m11-m22)
    angle = np.where(np.abs(a-b) < 1e-4, 0, angle)
    return np.column_stack((position, a, b, angle)).astype(np.float32)
