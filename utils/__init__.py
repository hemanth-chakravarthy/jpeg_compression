"""Utility functions for JPEG compression"""
from .dct import dct2d, idct2d, dct2d_fast, idct2d_fast
from .quantization import quantize, dequantize, get_quantization_table
from .zigzag import zigzag_scan, inverse_zigzag_scan
from .rle import run_length_encode, run_length_decode
from .huffman import HuffmanEncoder, HuffmanDecoder
from .metrics import calculate_mse, calculate_psnr, generate_performance_report

__all__ = [
    'dct2d', 'idct2d', 'dct2d_fast', 'idct2d_fast',
    'quantize', 'dequantize', 'get_quantization_table',
    'zigzag_scan', 'inverse_zigzag_scan',
    'run_length_encode', 'run_length_decode',
    'HuffmanEncoder', 'HuffmanDecoder',
    'calculate_mse', 'calculate_psnr', 'generate_performance_report'
]
