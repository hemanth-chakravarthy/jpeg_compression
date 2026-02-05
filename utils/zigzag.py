"""
Zigzag scan utilities for JPEG compression
"""

import numpy as np


# Zigzag scan order for 8x8 block
ZIGZAG_ORDER = np.array([
    0,  1,  5,  6,  14, 15, 27, 28,
    2,  4,  7,  13, 16, 26, 29, 42,
    3,  8,  12, 17, 25, 30, 41, 43,
    9,  11, 18, 24, 31, 40, 44, 53,
    10, 19, 23, 32, 39, 45, 52, 54,
    20, 22, 33, 38, 46, 51, 55, 60,
    21, 34, 37, 47, 50, 56, 59, 61,
    35, 36, 48, 49, 57, 58, 62, 63
])


# Inverse zigzag order (position in zigzag -> position in 2D)
INVERSE_ZIGZAG_ORDER = np.argsort(ZIGZAG_ORDER)


def zigzag_scan(block):
    """
    Convert 8x8 block to 1D array using zigzag scan
    
    Args:
        block: 8x8 numpy array
        
    Returns:
        64-element 1D array in zigzag order
    """
    # Flatten the block
    flat = block.flatten()
    
    # Reorder according to zigzag pattern
    return flat[ZIGZAG_ORDER]


def inverse_zigzag_scan(zigzag_array):
    """
    Convert 1D zigzag array back to 8x8 block
    
    Args:
        zigzag_array: 64-element array in zigzag order
        
    Returns:
        8x8 numpy array
    """
    # Create flat array in raster scan order
    flat = np.zeros(64, dtype=zigzag_array.dtype)
    flat[ZIGZAG_ORDER] = zigzag_array
    
    # Reshape to 8x8
    return flat.reshape(8, 8)


def visualize_zigzag_pattern():
    """
    Visualize the zigzag scan pattern
    
    Returns:
        8x8 array showing scan order (0-63)
    """
    pattern = np.zeros((8, 8), dtype=int)
    for i, pos in enumerate(ZIGZAG_ORDER):
        row = pos // 8
        col = pos % 8
        pattern[row, col] = i
    
    return pattern


# Alternative: Generate zigzag order dynamically
def generate_zigzag_order():
    """
    Generate zigzag scan order for 8x8 block
    
    Returns:
        Array of indices in zigzag order
    """
    order = []
    
    for diag in range(15):  # 0 to 14 diagonals
        if diag % 2 == 0:
            # Even diagonal: go up-right
            if diag < 8:
                row = diag
                col = 0
            else:
                row = 7
                col = diag - 7
            
            while row >= 0 and col < 8:
                if row < 8 and col < 8:
                    order.append(row * 8 + col)
                row -= 1
                col += 1
        else:
            # Odd diagonal: go down-left
            if diag < 8:
                row = 0
                col = diag
            else:
                row = diag - 7
                col = 7
            
            while row < 8 and col >= 0:
                if row < 8 and col < 8:
                    order.append(row * 8 + col)
                row += 1
                col -= 1
    
    return np.array(order)
