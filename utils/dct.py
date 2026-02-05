"""
DCT (Discrete Cosine Transform) Implementation - CORRECTED
Fixed scaling issues in matrix-based DCT
"""

import numpy as np


def dct_1d(vector):
    """
    1D DCT Type-II implementation
    
    Args:
        vector: 1D numpy array
        
    Returns:
        DCT coefficients
    """
    N = len(vector)
    result = np.zeros(N, dtype=np.float32)
    
    for k in range(N):
        sum_val = 0.0
        for n in range(N):
            sum_val += vector[n] * np.cos(np.pi * k * (2 * n + 1) / (2 * N))
        
        if k == 0:
            alpha = np.sqrt(1.0 / N)
        else:
            alpha = np.sqrt(2.0 / N)
        
        result[k] = alpha * sum_val
    
    return result


def idct_1d(coeffs):
    """
    1D Inverse DCT Type-II implementation
    
    Args:
        coeffs: DCT coefficients
        
    Returns:
        Reconstructed vector
    """
    N = len(coeffs)
    result = np.zeros(N, dtype=np.float32)
    
    for n in range(N):
        sum_val = 0.0
        for k in range(N):
            if k == 0:
                alpha = np.sqrt(1.0 / N)
            else:
                alpha = np.sqrt(2.0 / N)
            
            sum_val += alpha * coeffs[k] * np.cos(np.pi * k * (2 * n + 1) / (2 * N))
        
        result[n] = sum_val
    
    return result


def dct2d(block):
    """
    2D DCT using separable property (row-column method)
    
    Args:
        block: 8x8 numpy array
        
    Returns:
        8x8 DCT coefficients
    """
    # Apply 1D DCT to each row
    temp = np.zeros_like(block, dtype=np.float32)
    for i in range(8):
        temp[i, :] = dct_1d(block[i, :])
    
    # Apply 1D DCT to each column of the result
    result = np.zeros_like(block, dtype=np.float32)
    for j in range(8):
        result[:, j] = dct_1d(temp[:, j])
    
    return result


def idct2d(coeffs):
    """
    2D Inverse DCT using separable property
    
    Args:
        coeffs: 8x8 DCT coefficients
        
    Returns:
        8x8 reconstructed block
    """
    # Apply 1D IDCT to each row
    temp = np.zeros_like(coeffs, dtype=np.float32)
    for i in range(8):
        temp[i, :] = idct_1d(coeffs[i, :])
    
    # Apply 1D IDCT to each column
    result = np.zeros_like(coeffs, dtype=np.float32)
    for j in range(8):
        result[:, j] = idct_1d(temp[:, j])
    
    return result


# Fast DCT using matrix multiplication - CORRECTED VERSION
def create_dct_matrix():
    """
    Create 8x8 DCT transformation matrix
    
    Returns:
        8x8 DCT matrix
    """
    N = 8
    T = np.zeros((N, N), dtype=np.float32)
    
    for i in range(N):
        for j in range(N):
            if i == 0:
                T[i, j] = 1.0 / np.sqrt(N)
            else:
                T[i, j] = np.sqrt(2.0 / N) * np.cos(np.pi * i * (2 * j + 1) / (2 * N))
    
    return T


# Pre-compute DCT matrix for efficiency
DCT_MATRIX = create_dct_matrix()
DCT_MATRIX_T = DCT_MATRIX.T


def dct2d_fast(block):
    """
    Fast 2D DCT using matrix multiplication
    T * block * T^T where T is the DCT matrix
    
    Args:
        block: 8x8 numpy array
        
    Returns:
        8x8 DCT coefficients
    """
    return (DCT_MATRIX @ block.astype(np.float32) @ DCT_MATRIX_T).astype(np.float32)


def idct2d_fast(coeffs):
    """
    Fast 2D Inverse DCT using matrix multiplication
    T^T * coeffs * T where T is the DCT matrix
    
    Args:
        coeffs: 8x8 DCT coefficients
        
    Returns:
        8x8 reconstructed block
    """
    return (DCT_MATRIX_T @ coeffs.astype(np.float32) @ DCT_MATRIX).astype(np.float32)


# Test function to verify correctness
def test_dct_idct():
    """
    Test DCT/IDCT round trip
    """
    # Create a test block
    test_block = np.random.randint(0, 256, (8, 8)).astype(np.float32) - 128
    
    # Test slow version
    dct_result = dct2d(test_block)
    reconstructed = idct2d(dct_result)
    error_slow = np.max(np.abs(test_block - reconstructed))
    
    # Test fast version
    dct_result_fast = dct2d_fast(test_block)
    reconstructed_fast = idct2d_fast(dct_result_fast)
    error_fast = np.max(np.abs(test_block - reconstructed_fast))
    
    print(f"DCT/IDCT Test:")
    print(f"  Slow version max error: {error_slow:.6f}")
    print(f"  Fast version max error: {error_fast:.6f}")
    print(f"  Test {'PASSED' if error_slow < 0.01 and error_fast < 0.01 else 'FAILED'}")
    
    return error_slow < 0.01 and error_fast < 0.01


if __name__ == "__main__":
    test_dct_idct()