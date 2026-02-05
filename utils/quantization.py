"""
Quantization utilities for JPEG compression
"""

import numpy as np


# Standard JPEG luminance quantization table
JPEG_STANDARD_LUMINANCE_QUANTIZATION_TABLE = np.array([
    [16, 11, 10, 16, 24, 40, 51, 61],
    [12, 12, 14, 19, 26, 58, 60, 55],
    [14, 13, 16, 24, 40, 57, 69, 56],
    [14, 17, 22, 29, 51, 87, 80, 62],
    [18, 22, 37, 56, 68, 109, 103, 77],
    [24, 35, 55, 64, 81, 104, 113, 92],
    [49, 64, 78, 87, 103, 121, 120, 101],
    [72, 92, 95, 98, 112, 100, 103, 99]
], dtype=np.float32)


# Standard JPEG chrominance quantization table
JPEG_STANDARD_CHROMINANCE_QUANTIZATION_TABLE = np.array([
    [17, 18, 24, 47, 99, 99, 99, 99],
    [18, 21, 26, 66, 99, 99, 99, 99],
    [24, 26, 56, 99, 99, 99, 99, 99],
    [47, 66, 99, 99, 99, 99, 99, 99],
    [99, 99, 99, 99, 99, 99, 99, 99],
    [99, 99, 99, 99, 99, 99, 99, 99],
    [99, 99, 99, 99, 99, 99, 99, 99],
    [99, 99, 99, 99, 99, 99, 99, 99]
], dtype=np.float32)


def get_quantization_table(quality=50, table_type='luminance'):
    """
    Generate quantization table based on quality factor
    
    Args:
        quality: Quality factor (1-100)
                1 = lowest quality (maximum compression)
                100 = highest quality (minimum compression)
        table_type: 'luminance' or 'chrominance'
        
    Returns:
        8x8 quantization table
    """
    if quality < 1:
        quality = 1
    elif quality > 100:
        quality = 100
    
    # Select base table
    if table_type == 'chrominance':
        base_table = JPEG_STANDARD_CHROMINANCE_QUANTIZATION_TABLE.copy()
    else:
        base_table = JPEG_STANDARD_LUMINANCE_QUANTIZATION_TABLE.copy()
    
    # Scale table based on quality
    if quality < 50:
        scale = 5000 / quality
    else:
        scale = 200 - 2 * quality
    
    # Apply scaling
    table = np.floor((base_table * scale + 50) / 100)
    
    # Ensure no zero values (would cause division by zero in dequantization)
    table[table == 0] = 1
    
    return table.astype(np.float32)


def quantize(dct_block, quantization_table):
    """
    Quantize DCT coefficients
    
    Args:
        dct_block: 8x8 DCT coefficient block
        quantization_table: 8x8 quantization table
        
    Returns:
        Quantized coefficients
    """
    return np.round(dct_block / quantization_table).astype(np.int16)


def dequantize(quantized_block, quantization_table):
    """
    Dequantize coefficients
    
    Args:
        quantized_block: 8x8 quantized coefficient block
        quantization_table: 8x8 quantization table
        
    Returns:
        Dequantized DCT coefficients
    """
    return (quantized_block * quantization_table).astype(np.float32)
