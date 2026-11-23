"""VSA ellipse encoding and decoding.

All functions use labels [B, 5], matrices [2, D], and encodings [B, D].
"""

import numpy as np
import torch
from scipy.special import jv
from scipy.stats import norm


BESSEL_SCALE = 4.0
DEFAULT_MATRIX_ALPHA = 0.75
DEFAULT_MATRIX_SEED = 8814


# ---------------------------------------------------------------------------
# Bessel functions (CPU / CUDA compatible with autograd)
# ---------------------------------------------------------------------------

def _bessel_jv_device(order, x):
    j1 = torch.special.bessel_j1(x)
    if order == 1:
        return j1
    small = x.abs() < 0.5
    safe_x = torch.where(small, torch.ones_like(x), x)
    j2 = 2 * j1 / safe_x - torch.special.bessel_j0(x)
    term = torch.ones_like(x)
    series = term
    for k in range(1, 7):
        term = term * (-x.square() / 4) / (k * (order + k))
        series = series + term
    if order == 2:
        return torch.where(small, x.square() / 8 * series, j2)
    if order == 3:
        return torch.where(small, x.pow(3) / 48 * series, 4 * j2 / safe_x - j1)
    raise ValueError("device Bessel only supports J1, J2, J3")


def _bessel_jv(order, x):
    if x.device.type != "cpu":
        return _bessel_jv_device(order, x)
    value = jv(order, x.detach().cpu().numpy())
    return torch.as_tensor(value, dtype=x.dtype, device=x.device)


class BesselJ0Function(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x):
        ctx.save_for_backward(x)
        return torch.special.bessel_j0(x)

    @staticmethod
    def backward(ctx, grad_output):
        (x,) = ctx.saved_tensors
        derivative = -torch.special.bessel_j1(x)
        return grad_output * derivative


class BesselJ2Function(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x):
        ctx.save_for_backward(x)
        return _bessel_jv(2, x)

    @staticmethod
    def backward(ctx, grad_output):
        (x,) = ctx.saved_tensors
        derivative = 0.5 * (_bessel_jv(1, x) - _bessel_jv(3, x))
        return grad_output * derivative


# ---------------------------------------------------------------------------
# Matrix construction
# ---------------------------------------------------------------------------

def strict_standard_normal(d, seed=DEFAULT_MATRIX_SEED):
    np.random.seed(seed)
    probabilities = np.linspace(0, 1, d + 2)
    samples = norm.ppf(probabilities)[1:-1]
    np.random.shuffle(samples)
    return torch.tensor(samples, dtype=torch.float32)


def construct_matrix_A(
    pt_dim, enc_dim, alpha=DEFAULT_MATRIX_ALPHA, seed=DEFAULT_MATRIX_SEED, device=None
):
    matrix_A = torch.stack(
        [strict_standard_normal(enc_dim, seed + i) for i in range(pt_dim)],
        dim=0,
    ) * alpha
    if device is not None:
        matrix_A = matrix_A.to(device)
    return matrix_A


# ---------------------------------------------------------------------------
# Encoders
# ---------------------------------------------------------------------------

def encode_basic(ellipse_set, rnd_A, bessel_scale=BESSEL_SCALE):
    center_phase = ellipse_set[:, :2] @ rnd_A
    a = ellipse_set[:, 2:3]
    b = ellipse_set[:, 3:4]
    angle = ellipse_set[:, 4:5]
    cos_angle = torch.cos(angle)
    sin_angle = torch.sin(angle)
    major = a * (cos_angle * rnd_A[0] + sin_angle * rnd_A[1])
    minor = b * (cos_angle * rnd_A[1] - sin_angle * rnd_A[0])
    radius = torch.hypot(major, minor)
    magnitude = BesselJ0Function.apply(bessel_scale * radius)
    phase = torch.complex(torch.cos(center_phase), torch.sin(center_phase))
    return phase * magnitude


def encode_complete(ellipse_set, rnd_A, bessel_scale=BESSEL_SCALE):
    center_phase = ellipse_set[:, :2] @ rnd_A
    a = ellipse_set[:, 2:3]
    b = ellipse_set[:, 3:4]
    angle = ellipse_set[:, 4:5]
    cos_angle = torch.cos(angle)
    sin_angle = torch.sin(angle)
    major = a * (cos_angle * rnd_A[0] + sin_angle * rnd_A[1])
    minor = b * (cos_angle * rnd_A[1] - sin_angle * rnd_A[0])
    radius = torch.hypot(major, minor)
    argument = bessel_scale * radius
    j0 = BesselJ0Function.apply(argument)
    j2 = BesselJ2Function.apply(argument)
    directional = (major.square() - minor.square()) / (radius.square() + 1e-8)
    gamma = (a - b) / (a + b + 1e-8)
    magnitude = j0 + gamma * j2 * directional
    phase = torch.complex(torch.cos(center_phase), torch.sin(center_phase))
    return phase * magnitude


# ---------------------------------------------------------------------------
# Decoders
# ---------------------------------------------------------------------------

def decode_basic(encoded, matrix_A, bessel_scale=BESSEL_SCALE):
    vectors = encoded.detach()
    A = matrix_A
    position = torch.angle(vectors) @ torch.linalg.pinv(A)
    magnitude = torch.abs(vectors).clamp(0.0, 1.0)
    z = (1.0 - magnitude).clamp_min(1e-8)
    inverse_j0 = 2.0 * torch.sqrt(z) * (
        1.0 + 0.125 * z + 47.0 / 1152.0 * z.square()
    )
    radial_squared = (inverse_j0 / bessel_scale).square()
    A_1, A_2 = A
    design = torch.stack([A_1.square(), 2.0 * A_1 * A_2, A_2.square()], dim=1)
    coefficients = radial_squared @ torch.linalg.pinv(design).T
    m11, m12, m22 = coefficients.unbind(dim=1)
    half_trace = 0.5 * (m11 + m22)
    half_difference = 0.5 * (m11 - m22)
    eigen_radius = torch.sqrt(
        (half_difference.square() + m12.square()).clamp_min(1e-12)
    )
    eigenvalue_min = half_trace - eigen_radius
    eigenvalue_max = half_trace + eigen_radius
    radius_a = torch.sqrt(eigenvalue_max.clamp_min(1e-8))
    radius_b = torch.sqrt(eigenvalue_min.clamp_min(1e-8))
    angle = 0.5 * torch.atan2(2.0 * m12, m11 - m22)
    is_circle = torch.abs(radius_a - radius_b) < 1e-4
    angle = torch.where(is_circle, torch.zeros_like(angle), angle)
    return torch.stack(
        [position[:, 0], position[:, 1], radius_a, radius_b, angle], dim=1
    )


def decode_complete(encoded, matrix_A, bessel_scale=BESSEL_SCALE):
    vectors = encoded.detach()
    A = matrix_A
    A_1, A_2 = A
    position = torch.angle(vectors) @ torch.linalg.pinv(A)
    observed_signal = (1.0 - torch.abs(vectors)).clamp_min(0.0)
    design = torch.stack([A_1.square(), 2.0 * A_1 * A_2, A_2.square()], dim=1)
    design_pinv = torch.linalg.pinv(design).T
    fourth_order_signal = torch.zeros_like(observed_signal)
    for correction in range(4):
        quadratic_signal = (observed_signal - fourth_order_signal).clamp_min(0.0)
        coefficients = quadratic_signal @ design_pinv
        m11, m12, m22 = coefficients.unbind(dim=1)
        half_trace = 0.5 * (m11 + m22)
        half_difference = 0.5 * (m11 - m22)
        eigen_radius = torch.sqrt(
            (half_difference.square() + m12.square()).clamp_min(1e-12)
        )
        eigenvalue_min = (half_trace - eigen_radius).clamp_min(1e-8)
        eigenvalue_max = (half_trace + eigen_radius).clamp_min(1e-8)
        eigenvalue_ratio = (eigenvalue_min / eigenvalue_max).clamp(0.0, 1.0)
        cubic_scale = 1.0 + eigenvalue_ratio
        axis_ratio = (
            2.0 * torch.sqrt(cubic_scale)
            * torch.cos(torch.acos(-torch.rsqrt(cubic_scale)) / 3.0)
            - 1.0
        ).clamp(0.0, 1.0)
        radius_a = torch.sqrt(
            8.0 * eigenvalue_max * (1.0 + axis_ratio)
            / (bessel_scale**2 * (1.0 + 3.0 * axis_ratio))
        )
        radius_b = radius_a * axis_ratio
        angle = 0.5 * torch.atan2(2.0 * m12, m11 - m22)
        angle = torch.where(
            torch.abs(radius_a - radius_b) < 1e-4,
            torch.zeros_like(angle),
            angle,
        )
        parameters = torch.stack(
            [position[:, 0], position[:, 1], radius_a, radius_b, angle], dim=1
        )
        if correction == 3:
            break
        a = radius_a.unsqueeze(1)
        b = radius_b.unsqueeze(1)
        theta = angle.unsqueeze(1)
        q1 = torch.cos(theta) * A_1 + torch.sin(theta) * A_2
        q2 = torch.cos(theta) * A_2 - torch.sin(theta) * A_1
        z_squared = bessel_scale**2 * (
            a.square() * q1.square() + b.square() * q2.square()
        )
        directional = bessel_scale**2 * (
            a.square() * q1.square() - b.square() * q2.square()
        )
        gamma = (1.0 - b / a.clamp_min(torch.finfo(a.dtype).eps)) / (
            1.0 + b / a.clamp_min(torch.finfo(a.dtype).eps)
        )
        fourth_order_signal = (
            -z_squared.square() / 64.0
            + gamma * z_squared * directional / 96.0
        )
    return parameters


# ---------------------------------------------------------------------------
# Unified API
# ---------------------------------------------------------------------------

def Encode_VSA(label, A, isELL=True, mode="basic", bessel_scale=None):
    """Encode labels [B, 5] to complex vectors [B, D].

    ``basic`` is the J0 boundary representation, ``complete`` adds J2. For
    ``isELL=False`` only the center point is encoded. The scale defaults to
    4.0 for boundaries.
    """
    if mode not in ("basic", "complete"):
        raise ValueError(f"Unknown VSA encoding mode: {mode}")
    if mode == "complete" and not isELL:
        raise ValueError("complete mode requires isELL=True")

    if not isELL:
        projection = label[:, :2] @ A
        return torch.complex(torch.cos(projection), torch.sin(projection))

    encoder = (
        encode_basic
        if mode == "basic"
        else encode_complete
    )
    return encoder(
        label, A,
        bessel_scale=BESSEL_SCALE if bessel_scale is None else bessel_scale,
    )


def Decode_VSA(VSA, A, isELL=True, decode_cache=None, mode="basic", bessel_scale=None):
    """Decode complex vectors [B, D] to [x, y, a, b, angle].

    Use the same ``mode`` and ``bessel_scale`` as the encoder. The ellipse
    decoders are direct approximations and detach the input encoding.
    """
    if mode not in ("basic", "complete"):
        raise ValueError(f"Unknown VSA decoding mode: {mode}")
    if mode == "complete" and not isELL:
        raise ValueError("complete mode requires isELL=True")

    if not isELL:
        position_pinv = (
            torch.linalg.pinv(A) if decode_cache is None
            else decode_cache["A_pinv"]
        )
        position = torch.angle(VSA) @ position_pinv
        zeros = torch.zeros_like(position[:, 0])
        return torch.stack(
            [position[:, 0], position[:, 1], zeros, zeros, zeros], dim=1
        )

    decoder = (
        decode_basic
        if mode == "basic"
        else decode_complete
    )
    return decoder(
        VSA, A,
        bessel_scale=BESSEL_SCALE if bessel_scale is None else bessel_scale,
    )


if __name__ == "__main__":
    matrix_A = construct_matrix_A(2, 512)
    label = torch.tensor([[0.3, 0.5, 0.1, 0.09, 1.0]])
    for mode in ("basic", "complete"):
        encoded = Encode_VSA(label, matrix_A, mode=mode)
        print(mode, Decode_VSA(encoded, matrix_A, mode=mode))
