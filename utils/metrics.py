"""
Performance Evaluation Utilities
Calculate compression metrics: PSNR, MSE, Compression Ratio
"""

import numpy as np


def calculate_mse(original, reconstructed):
    """
    Calculate Mean Squared Error
    
    Args:
        original: Original image
        reconstructed: Reconstructed image
        
    Returns:
        MSE value
    """
    if original.shape != reconstructed.shape:
        raise ValueError("Images must have the same dimensions")
    
    mse = np.mean((original.astype(np.float32) - reconstructed.astype(np.float32)) ** 2)
    return mse


def calculate_psnr(original, reconstructed, max_pixel_value=255):
    """
    Calculate Peak Signal-to-Noise Ratio
    
    Args:
        original: Original image
        reconstructed: Reconstructed image
        max_pixel_value: Maximum possible pixel value (255 for 8-bit)
        
    Returns:
        PSNR value in dB
    """
    mse = calculate_mse(original, reconstructed)
    
    if mse == 0:
        return float('inf')
    
    psnr = 10 * np.log10((max_pixel_value ** 2) / mse)
    return psnr


def calculate_compression_ratio(original_size, compressed_size):
    """
    Calculate compression ratio
    
    Args:
        original_size: Size of original image in bytes
        compressed_size: Size of compressed image in bytes
        
    Returns:
        Compression ratio
    """
    return original_size / compressed_size


def format_size(size_bytes):
    """
    Format size in human-readable format
    
    Args:
        size_bytes: Size in bytes
        
    Returns:
        Formatted string
    """
    for unit in ['B', 'KB', 'MB', 'GB']:
        if size_bytes < 1024.0:
            return f"{size_bytes:.2f} {unit}"
        size_bytes /= 1024.0
    return f"{size_bytes:.2f} TB"


def generate_performance_report(original_image, reconstructed_image, 
                                original_size, compressed_size):
    """
    Generate comprehensive performance report
    
    Args:
        original_image: Original image array
        reconstructed_image: Reconstructed image array
        original_size: Original file size in bytes
        compressed_size: Compressed file size in bytes
        
    Returns:
        Dictionary with performance metrics
    """
    mse = calculate_mse(original_image, reconstructed_image)
    psnr = calculate_psnr(original_image, reconstructed_image)
    compression_ratio = calculate_compression_ratio(original_size, compressed_size)
    space_saving = (1 - compressed_size / original_size) * 100
    
    report = {
        'original_size': original_size,
        'compressed_size': compressed_size,
        'original_size_formatted': format_size(original_size),
        'compressed_size_formatted': format_size(compressed_size),
        'compression_ratio': compression_ratio,
        'space_saving_percent': space_saving,
        'mse': mse,
        'psnr': psnr
    }
    
    return report


def print_performance_report(report):
    """
    Print performance report in formatted way
    
    Args:
        report: Performance report dictionary
    """
    print("\n" + "="*60)
    print("PERFORMANCE EVALUATION REPORT")
    print("="*60)
    print(f"Original Image Size:      {report['original_size_formatted']}")
    print(f"Compressed Image Size:    {report['compressed_size_formatted']}")
    print(f"Compression Ratio:        {report['compression_ratio']:.2f}:1")
    print(f"Space Saving:             {report['space_saving_percent']:.2f}%")
    print(f"MSE:                      {report['mse']:.4f}")
    print(f"PSNR:                     {report['psnr']:.2f} dB")
    print("="*60 + "\n")


def calculate_quality_metrics(original, reconstructed):
    """
    Calculate multiple quality metrics
    
    Args:
        original: Original image
        reconstructed: Reconstructed image
        
    Returns:
        Dictionary with various quality metrics
    """
    mse = calculate_mse(original, reconstructed)
    psnr = calculate_psnr(original, reconstructed)
    
    # Root Mean Squared Error
    rmse = np.sqrt(mse)
    
    # Mean Absolute Error
    mae = np.mean(np.abs(original.astype(np.float32) - reconstructed.astype(np.float32)))
    
    # Maximum Absolute Error
    max_error = np.max(np.abs(original.astype(np.float32) - reconstructed.astype(np.float32)))
    
    metrics = {
        'mse': mse,
        'rmse': rmse,
        'mae': mae,
        'max_error': max_error,
        'psnr': psnr
    }
    
    return metrics
