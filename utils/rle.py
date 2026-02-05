"""
Run-Length Encoding (RLE) for AC coefficients
"""

import numpy as np


def run_length_encode(ac_coeffs):
    """
    Run-length encode AC coefficients
    
    Args:
        ac_coeffs: Array of 63 AC coefficients (after DC)
        
    Returns:
        List of (run_length, value) tuples
        run_length: number of zeros before this coefficient
        value: non-zero coefficient value
        
        Special: (0, 0) represents End-of-Block (EOB)
    """
    rle = []
    zero_count = 0
    
    for i, coeff in enumerate(ac_coeffs):
        if coeff == 0:
            zero_count += 1
        else:
            # Handle runs longer than 15 with ZRL (Zero Run Length)
            while zero_count > 15:
                rle.append((15, 0))  # ZRL: 15 zeros
                zero_count -= 16
            
            rle.append((zero_count, int(coeff)))
            zero_count = 0
    
    # Add EOB (End of Block) if there are trailing zeros
    if zero_count > 0 or len(rle) == 0:
        rle.append((0, 0))  # EOB
    
    return rle


def run_length_decode(rle):
    """
    Decode run-length encoded AC coefficients
    
    Args:
        rle: List of (run_length, value) tuples
        
    Returns:
        Array of 63 AC coefficients
    """
    ac_coeffs = np.zeros(63, dtype=np.float32)
    position = 0
    
    for run, value in rle:
        # EOB marker
        if run == 0 and value == 0:
            break
        
        # Skip zeros
        position += run
        
        # Check bounds
        if position >= 63:
            break
        
        # Place non-zero coefficient
        ac_coeffs[position] = value
        position += 1
    
    return ac_coeffs


def calculate_rle_size(rle):
    """
    Calculate the size of RLE encoded data
    
    Args:
        rle: List of (run_length, value) tuples
        
    Returns:
        Number of symbols
    """
    return len(rle)


def visualize_rle(ac_coeffs):
    """
    Visualize RLE encoding for debugging
    
    Args:
        ac_coeffs: Array of AC coefficients
        
    Returns:
        String representation of RLE
    """
    rle = run_length_encode(ac_coeffs)
    
    result = []
    for run, value in rle:
        if run == 0 and value == 0:
            result.append("EOB")
        elif run == 15 and value == 0:
            result.append("ZRL")
        else:
            result.append(f"({run},{value})")
    
    return " ".join(result)
