"""
Morton (Z-order) layout utilities for 3D volumes.

Morton codes interleave the bits of (z, y, x) coordinates, placing spatially
nearby voxels close together in memory. This improves cache locality for
3D access patterns like ray marching.

Convention: x varies fastest (bits 0,3,6,...), y next (1,4,7,...), z slowest (2,5,8,...)
"""

import drjit as dr
from drjit.auto.ad import UInt32, Float, TensorXf

# Maximum bits per component (10 bits = coordinates up to 1023)
MAX_BITS = 10

# Dilated masks for each component
# x-bits at positions 0,3,6,9,... ; y-bits at 1,4,7,10,... ; z-bits at 2,5,8,11,...
X_MASK = sum(1 << (3 * i) for i in range(MAX_BITS))      # 0x09249249
Y_MASK = sum(1 << (3 * i + 1) for i in range(MAX_BITS))  # 0x12492492
Z_MASK = sum(1 << (3 * i + 2) for i in range(MAX_BITS))  # 0x24924924

# Complement masks (for 30-bit Morton codes)
MORTON_BITS = 3 * MAX_BITS  # 30 bits
ALL_BITS = (1 << MORTON_BITS) - 1
NOT_X_MASK = ALL_BITS ^ X_MASK
NOT_Y_MASK = ALL_BITS ^ Y_MASK
NOT_Z_MASK = ALL_BITS ^ Z_MASK


def next_power_of_2(n: int) -> int:
    """Return the smallest power of 2 >= n."""
    if n <= 0:
        return 1
    return 1 << (n - 1).bit_length()


def spread_bits_3d(v: UInt32) -> UInt32:
    """
    Spread bits of v so that each bit is separated by 2 zeros.
    Supports up to 10 input bits -> 30 output bits.
    """
    v = (v | (v << 16)) & UInt32(0x030000FF)
    v = (v | (v << 8)) & UInt32(0x0300F00F)
    v = (v | (v << 4)) & UInt32(0x030C30C3)
    v = (v | (v << 2)) & UInt32(0x09249249)
    return v


def morton_encode_3d(z: UInt32, y: UInt32, x: UInt32) -> UInt32:
    """Encode 3D coordinates to Morton code."""
    return spread_bits_3d(x) | (spread_bits_3d(y) << 1) | (spread_bits_3d(z) << 2)


def morton_inc_x(m: UInt32) -> UInt32:
    """Increment the x-component of a Morton code by 1."""
    sum_x = ((m | UInt32(NOT_X_MASK)) + 1) & UInt32(X_MASK)
    return sum_x | (m & UInt32(NOT_X_MASK))


def morton_inc_y(m: UInt32) -> UInt32:
    """Increment the y-component of a Morton code by 1."""
    sum_y = ((m | UInt32(NOT_Y_MASK)) + 1) & UInt32(Y_MASK)
    return sum_y | (m & UInt32(NOT_Y_MASK))


def morton_inc_z(m: UInt32) -> UInt32:
    """Increment the z-component of a Morton code by 1."""
    sum_z = ((m | UInt32(NOT_Z_MASK)) + 1) & UInt32(Z_MASK)
    return sum_z | (m & UInt32(NOT_Z_MASK))


def to_morton_layout(tensor: TensorXf) -> tuple:
    """
    Convert a 3D tensor from linear (ZYX) to Morton layout.

    Args:
        tensor: Input tensor of shape (Z, Y, X) in linear layout

    Returns:
        Tuple of (morton_array: Float, original_shape, padded_shape)
    """
    Z, Y, X = tensor.shape
    side = next_power_of_2(max(tensor.shape))
    padded_shape = (side, side, side)
    padded_size = side ** 3

    # Create index arrays for original tensor voxels
    n = Z * Y * X
    linear_idx = dr.arange(UInt32, n)

    # Convert linear index to (z, y, x)
    x_idx = linear_idx % X
    y_idx = (linear_idx // X) % Y
    z_idx = linear_idx // (X * Y)

    # Compute Morton index for each voxel
    morton_idx = morton_encode_3d(z_idx, y_idx, x_idx)

    # Scatter values to Morton layout (gradients flow through scatter)
    morton_array = dr.zeros(Float, padded_size)
    dr.scatter(morton_array, tensor.array, morton_idx)

    return morton_array, tensor.shape, padded_shape


def from_morton_layout(morton_array: Float, original_shape: tuple) -> TensorXf:
    """
    Convert a Morton-layout array back to linear (ZYX) tensor.

    Args:
        morton_array: Flat array in Morton layout
        original_shape: Original tensor shape (Z, Y, X)

    Returns:
        TensorXf in linear layout
    """
    Z, Y, X = original_shape
    n = Z * Y * X
    linear_idx = dr.arange(UInt32, n)

    x_idx = linear_idx % X
    y_idx = (linear_idx // X) % Y
    z_idx = linear_idx // (X * Y)

    morton_idx = morton_encode_3d(z_idx, y_idx, x_idx)

    values = dr.gather(Float, morton_array, morton_idx)
    return TensorXf(values, original_shape)
