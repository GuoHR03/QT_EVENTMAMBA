"""Ellipse geometry shared by the UI and offline prediction tools."""

import math


def transform_ellipse_axes(major, minor, angle, scale_width, scale_height):
    """Apply anisotropic image scaling to a rotated normalized ellipse."""
    cos_angle = math.cos(angle)
    sin_angle = math.sin(angle)
    major_squared = float(major) ** 2
    minor_squared = float(minor) ** 2
    scale_width_squared = float(scale_width) ** 2
    scale_height_squared = float(scale_height) ** 2

    covariance_xx = scale_width_squared * (
        major_squared * cos_angle**2 + minor_squared * sin_angle**2
    )
    covariance_yy = scale_height_squared * (
        major_squared * sin_angle**2 + minor_squared * cos_angle**2
    )
    covariance_xy = (
        float(scale_width)
        * float(scale_height)
        * (major_squared - minor_squared)
        * sin_angle
        * cos_angle
    )

    discriminant = math.hypot(
        covariance_xx - covariance_yy,
        2.0 * covariance_xy,
    )
    transformed_major = math.sqrt(
        max(0.0, 0.5 * (covariance_xx + covariance_yy + discriminant))
    )
    transformed_minor = math.sqrt(
        max(0.0, 0.5 * (covariance_xx + covariance_yy - discriminant))
    )
    transformed_angle = 0.5 * math.atan2(
        2.0 * covariance_xy,
        covariance_xx - covariance_yy,
    )
    return transformed_major, transformed_minor, transformed_angle
