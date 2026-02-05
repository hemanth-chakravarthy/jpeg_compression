"""
Test Script - Verify JPEG Compression Pipeline
Run this to test each component independently
"""

import numpy as np
import sys
import os

# Add to path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from utils.dct import dct2d, idct2d, dct2d_fast, idct2d_fast
from utils.quantization import quantize, dequantize, get_quantization_table
from utils.zigzag import zigzag_scan, inverse_zigzag_scan


def test_dct():
    """Test DCT and IDCT"""
    print("Testing DCT/IDCT...")
    
    # Create test block (shifted to -128 to 127 range)
    test_block = np.array([
        [52, 55, 61, 66, 70, 61, 64, 73],
        [63, 59, 55, 90, 109, 85, 69, 72],
        [62, 59, 68, 113, 144, 104, 66, 73],
        [63, 58, 71, 122, 154, 106, 70, 69],
        [67, 61, 68, 104, 126, 88, 68, 70],
        [79, 65, 60, 70, 77, 68, 58, 75],
        [85, 71, 64, 59, 55, 61, 65, 83],
        [87, 79, 69, 68, 65, 76, 78, 94]
    ], dtype=np.float32) - 128
    
    # Test slow DCT
    dct_result = dct2d(test_block)
    reconstructed_slow = idct2d(dct_result)
    error_slow = np.max(np.abs(test_block - reconstructed_slow))
    
    # Test fast DCT
    dct_result_fast = dct2d_fast(test_block)
    reconstructed_fast = idct2d_fast(dct_result_fast)
    error_fast = np.max(np.abs(test_block - reconstructed_fast))
    
    print(f"  Original block sample: {test_block[0, 0]:.2f}")
    print(f"  DCT coefficient [0,0]: {dct_result[0, 0]:.2f}")
    print(f"  Slow DCT/IDCT error: {error_slow:.6f}")
    print(f"  Fast DCT/IDCT error: {error_fast:.6f}")
    
    if error_slow < 0.01 and error_fast < 0.01:
        print("  ✓ DCT/IDCT test PASSED")
        return True
    else:
        print("  ✗ DCT/IDCT test FAILED")
        return False


def test_quantization():
    """Test quantization and dequantization"""
    print("\nTesting Quantization...")
    
    # Create DCT coefficients
    dct_coeffs = np.array([
        [-416, -33, -60, 32, 48, -40, 0, 0],
        [0, -24, -56, 19, 26, 0, 0, 0],
        [-42, 13, 80, -24, -40, 0, 0, 0],
        [-42, 17, 44, -29, 0, 0, 0, 0],
        [18, 0, 0, 0, 0, 0, 0, 0],
        [0, 0, 0, 0, 0, 0, 0, 0],
        [0, 0, 0, 0, 0, 0, 0, 0],
        [0, 0, 0, 0, 0, 0, 0, 0]
    ], dtype=np.float32)
    
    q_table = get_quantization_table(50)
    
    # Quantize
    quantized = quantize(dct_coeffs, q_table)
    
    # Dequantize
    dequantized = dequantize(quantized, q_table)
    
    print(f"  Original DCT[0,0]: {dct_coeffs[0, 0]:.2f}")
    print(f"  Quantized[0,0]: {quantized[0, 0]}")
    print(f"  Dequantized[0,0]: {dequantized[0, 0]:.2f}")
    print(f"  Quantization table[0,0]: {q_table[0, 0]:.0f}")
    
    # Check if quantization is working
    expected = np.round(dct_coeffs[0, 0] / q_table[0, 0])
    if quantized[0, 0] == expected:
        print("  ✓ Quantization test PASSED")
        return True
    else:
        print("  ✗ Quantization test FAILED")
        return False


def test_zigzag():
    """Test zigzag scan"""
    print("\nTesting Zigzag Scan...")
    
    # Create test block
    test_block = np.arange(64).reshape(8, 8)
    
    # Zigzag scan
    zigzag = zigzag_scan(test_block)
    
    # Inverse zigzag
    reconstructed = inverse_zigzag_scan(zigzag)
    
    error = np.max(np.abs(test_block - reconstructed))
    
    print(f"  Original[0,0]: {test_block[0, 0]}")
    print(f"  Zigzag[0]: {zigzag[0]}")
    print(f"  Reconstructed[0,0]: {reconstructed[0, 0]}")
    print(f"  Error: {error}")
    
    if error == 0:
        print("  ✓ Zigzag test PASSED")
        return True
    else:
        print("  ✗ Zigzag test FAILED")
        return False


def test_full_pipeline():
    """Test complete encode-decode pipeline on a single block"""
    print("\nTesting Full Pipeline (Single Block)...")
    
    # Use a deterministic, low-frequency test block (closely matches natural image content)
    original_block = np.array([
        [52, 55, 61, 66, 70, 61, 64, 73],
        [63, 59, 55, 90, 109, 85, 69, 72],
        [62, 59, 68, 113, 144, 104, 66, 73],
        [63, 58, 71, 122, 154, 106, 70, 69],
        [67, 61, 68, 104, 126, 88, 68, 70],
        [79, 65, 60, 70, 77, 68, 58, 75],
        [85, 71, 64, 59, 55, 61, 65, 83],
        [87, 79, 69, 68, 65, 76, 78, 94]
    ], dtype=np.float32)
    
    print(f"  Original block mean: {original_block.mean():.2f}")
    
    # Encode
    shifted = original_block - 128
    dct_coeffs = dct2d_fast(shifted)
    q_table = get_quantization_table(50)
    quantized = quantize(dct_coeffs, q_table)
    zigzag = zigzag_scan(quantized)
    
    # Decode
    reconstructed_2d = inverse_zigzag_scan(zigzag)
    dequantized = dequantize(reconstructed_2d, q_table)
    spatial = idct2d_fast(dequantized)
    unshifted = spatial + 128
    clipped = np.clip(unshifted, 0, 255)
    
    print(f"  Reconstructed block mean: {clipped.mean():.2f}")
    
    # Calculate error
    mse = np.mean((original_block - clipped) ** 2)
    psnr = 10 * np.log10(255**2 / mse) if mse > 0 else float('inf')
    
    print(f"  MSE: {mse:.2f}")
    print(f"  PSNR: {psnr:.2f} dB")
    
    if psnr > 25:  # Reasonable quality for Q=50
        print("  ✓ Full pipeline test PASSED")
        return True
    else:
        print("  ✗ Full pipeline test FAILED (quality too low)")
        return False


def main():
    """Run all tests"""
    print("="*60)
    print("JPEG COMPRESSION PIPELINE TEST")
    print("="*60)
    
    results = []
    
    results.append(test_dct())
    results.append(test_quantization())
    results.append(test_zigzag())
    results.append(test_full_pipeline())
    
    print("\n" + "="*60)
    if all(results):
        print("ALL TESTS PASSED ✓")
        print("Your JPEG implementation is working correctly!")
    else:
        print("SOME TESTS FAILED ✗")
        print("Please fix the failing components before using the full system.")
    print("="*60)


if __name__ == "__main__":
    main()