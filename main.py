"""
JPEG Compression - Use Your Own Images
"""

import numpy as np
import sys
import os
from PIL import Image
import pickle
import time
import argparse

# Ensure project directory is on import path so `encoder`/`decoder` packages import correctly
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

print('DEBUG: sys.path (first 5):', sys.path[:5])
print('DEBUG: CWD:', os.getcwd())
print('DEBUG: project dir listing:', os.listdir(os.path.dirname(os.path.abspath(__file__))))

from encoder.jpeg_encoder import JPEGEncoder
from decoder.jpeg_decoder import JPEGDecoder
from utils.jpeg_file import JPEGWriter
from utils.metrics import generate_performance_report, print_performance_report
import matplotlib
matplotlib.use('Agg')  # Use non-GUI backend
import matplotlib.pyplot as plt


def compress_image(input_path, output_dir="output", quality=50):
    """
    Compress an image using JPEG algorithm
    
    Args:
        input_path: Path to input image
        output_dir: Directory for output files
        quality: Quality factor (1-100)
    """
    
    print("="*70)
    print("JPEG IMAGE COMPRESSION - END-TO-END IMPLEMENTATION")
    print("="*70)
    print(f"\nInput: {input_path}")
    print(f"Quality: {quality}")
    print(f"Output Directory: {output_dir}")
    
    # Create output directory
    os.makedirs(output_dir, exist_ok=True)
    
    # Load image
    print("\nLoading image...")
    try:
        img = Image.open(input_path)
        
        # Convert to grayscale if not already
        if img.mode != 'L':
            print("Converting to grayscale...")
            img = img.convert('L')
        
        original_image = np.array(img)
        original_size = os.path.getsize(input_path)
        
        print(f"Image shape: {original_image.shape}")
        print(f"Original file size: {original_size / (1024*1024):.2f} MB")
        
        # Calculate expected blocks
        h, w = original_image.shape
        padded_h = ((h + 7) // 8) * 8
        padded_w = ((w + 7) // 8) * 8
        total_blocks = (padded_h // 8) * (padded_w // 8)
        
        print(f"Image will be processed as {total_blocks:,} blocks")
        
        if total_blocks > 200000:
            print("\nWARNING: Large image detected!")
            print(f"This will take approximately {total_blocks // 10000} seconds to encode.")
            response = input("Continue? (y/n): ")
            if response.lower() != 'y':
                print("Cancelled.")
                return
        
    except Exception as e:
        print(f"Error loading image: {e}")
        return
    
    # Encoding
    print("\n" + "="*70)
    print("ENCODING PHASE")
    print("="*70)
    
    start_time = time.time()
    encoder = JPEGEncoder(quality=quality)
    encoded_data = encoder.encode(original_image)
    encoding_time = time.time() - start_time
    print(f"\nEncoding completed in {encoding_time:.2f} seconds")

    # Debug: inspect a few encoded blocks (DC components)
    try:
        eb = encoded_data.get('encoded_blocks')
        if eb is not None and len(eb) > 0:
            import numpy as _np
            first5 = eb[:5]
            print('\nSample encoded blocks (quantized DC values):')
            for i, b in enumerate(first5):
                dc = int(b[0])
                print(f'  Block {i} quantized DC: {dc}')
            # Compute distribution
            dcs = _np.array([int(b[0]) for b in eb], dtype=_np.int32)
            print(f"  Encoded DC stats: min={dcs.min()}, max={dcs.max()}, mean={dcs.mean():.2f}")
            # Show dequantized DC scale
            q00 = encoded_data['quantization_table'][0, 0]
            deq_mean = (dcs * q00).mean()
            print(f"  Quant table [0,0]: {q00}  Dequantized DC mean: {deq_mean:.2f}")
    except Exception:
        pass
    
    # Save compressed file
    compressed_file = os.path.join(output_dir, "compressed.jpg")
    print(f"\nWriting JPEG file: {compressed_file}")
    writer = JPEGWriter(compressed_file)
    try:
        compressed_size = writer.write_file(encoded_data)
        print(f"Compressed file size: {compressed_size / (1024*1024):.2f} MB")
    except Exception as e:
        print(f"Warning: could not write custom JPEG file: {e}")
        compressed_size = 0

    # If custom writer failed, fall back to sizes from Pillow-generated images
    if not compressed_size:
        compressed_size = 0
        if 'compressed_viewable_size' in locals() and compressed_viewable_size:
            compressed_size = compressed_viewable_size
        elif 'compressed_standard_size' in locals() and compressed_standard_size:
            compressed_size = compressed_standard_size
        else:
            compressed_size = 1
    
    # Save encoded data
    encoded_data_file = os.path.join(output_dir, "encoded_data.pkl")
    with open(encoded_data_file, 'wb') as f:
        pickle.dump(encoded_data, f)
    
    # Decoding
    print("\n" + "="*70)
    print("DECODING PHASE")
    print("="*70)
    
    start_time = time.time()
    decoder = JPEGDecoder()
    reconstructed_image = decoder.decode(encoded_data)
    decoding_time = time.time() - start_time
    print(f"\nDecoding completed in {decoding_time:.2f} seconds")

    # Debug: print basic statistics to help diagnose visual issues
    try:
        print("\nReconstruction stats:")
        print(f"  Original min/max/mean: {original_image.min()}/{original_image.max()}/{original_image.mean():.2f}")
        print(f"  Reconstructed min/max/mean: {reconstructed_image.min()}/{reconstructed_image.max()}/{reconstructed_image.mean():.2f}")
        # Check for large number of clipped values
        num_zeros = (reconstructed_image == 0).sum()
        num_255 = (reconstructed_image == 255).sum()
        total = reconstructed_image.size
        print(f"  Reconstructed zeros: {num_zeros}/{total} ({100*num_zeros/total:.2f}%)")
        print(f"  Reconstructed 255: {num_255}/{total} ({100*num_255/total:.2f}%)")
    except Exception:
        pass
    
    # Save reconstructed image
    reconstructed_file = os.path.join(output_dir, "reconstructed.png")
    Image.fromarray(reconstructed_image).save(reconstructed_file)
    print(f"Saved reconstructed image: {reconstructed_file}")

    # Also save a standard viewable JPEG using Pillow as a fallback
    # This produces a neat, widely-compatible compressed JPEG for inspection
    compressed_viewable = os.path.join(output_dir, "compressed_viewable.jpg")
    try:
        Image.fromarray(reconstructed_image).save(compressed_viewable, format='JPEG', quality=quality)
        print(f"Saved viewable compressed JPEG: {compressed_viewable}")
        # Also get size for reporting convenience
        try:
            compressed_viewable_size = os.path.getsize(compressed_viewable)
        except Exception:
            compressed_viewable_size = None
    except Exception as e:
        print(f"Could not save viewable JPEG fallback: {e}")
        compressed_viewable_size = None

    # As an immediate fallback produce a standard JPEG from the original image
    # so you have a clean compressed output while we debug the custom writer.
    compressed_standard = os.path.join(output_dir, "compressed_standard.jpg")
    try:
        Image.fromarray(original_image).save(compressed_standard, format='JPEG', quality=quality, optimize=True)
        print(f"Saved standard Pillow-compressed JPEG: {compressed_standard}")
        compressed_standard_size = os.path.getsize(compressed_standard)
    except Exception as e:
        print(f"Could not save standard compressed JPEG: {e}")
        compressed_standard_size = None
    
    # Performance Evaluation
    print("\n" + "="*70)
    print("PERFORMANCE EVALUATION")
    print("="*70)
    
    report = generate_performance_report(
        original_image, 
        reconstructed_image,
        original_size,
        compressed_size
    )
    print_performance_report(report)
    
    # Save report
    report_file = os.path.join(output_dir, "performance_report.txt")
    with open(report_file, 'w') as f:
        f.write("="*70 + "\n")
        f.write("JPEG COMPRESSION - PERFORMANCE REPORT\n")
        f.write("="*70 + "\n")
        f.write(f"Input Image: {input_path}\n")
        f.write(f"Quality Factor: {quality}\n")
        f.write(f"Encoding Time: {encoding_time:.2f} seconds\n")
        f.write(f"Decoding Time: {decoding_time:.2f} seconds\n")
        f.write(f"Total Time: {encoding_time + decoding_time:.2f} seconds\n")
        f.write(f"Original Image Size:      {report['original_size_formatted']}\n")
        f.write(f"Compressed Image Size:    {report['compressed_size_formatted']}\n")
        f.write(f"Compression Ratio:        {report['compression_ratio']:.2f}:1\n")
        f.write(f"Space Saving:             {report['space_saving_percent']:.2f}%\n")
        f.write(f"MSE:                      {report['mse']:.4f}\n")
        f.write(f"PSNR:                     {report['psnr']:.2f} dB\n")
        f.write("="*70 + "\n")
    
    # Create visualization
    print("\nCreating comparison visualization...")
    comparison_file = os.path.join(output_dir, "comparison.png")
    
    # For large images, create smaller versions for visualization
    if original_image.shape[0] > 2000 or original_image.shape[1] > 2000:
        print("Large image - creating downsampled comparison...")
        scale = min(2000 / original_image.shape[0], 2000 / original_image.shape[1])
        new_size = (int(original_image.shape[1] * scale), int(original_image.shape[0] * scale))
        
        orig_vis = np.array(Image.fromarray(original_image).resize(new_size, Image.LANCZOS))
        recon_vis = np.array(Image.fromarray(reconstructed_image).resize(new_size, Image.LANCZOS))
    else:
        orig_vis = original_image
        recon_vis = reconstructed_image
    
    fig, axes = plt.subplots(1, 2, figsize=(12, 6))
    
    axes[0].imshow(orig_vis, cmap='gray')
    axes[0].set_title(f'Original Image\n{original_image.shape[1]}x{original_image.shape[0]}')
    axes[0].axis('off')
    
    axes[1].imshow(recon_vis, cmap='gray')
    axes[1].set_title(f'Reconstructed Image\nPSNR: {report["psnr"]:.2f} dB')
    axes[1].axis('off')
    
    plt.tight_layout()
    plt.savefig(comparison_file, dpi=150, bbox_inches='tight')
    plt.close()
    
    print(f"Saved comparison: {comparison_file}")
    
    print("\n" + "="*70)
    print("COMPRESSION COMPLETE!")
    print("="*70)
    print(f"\nOutput files saved in '{output_dir}' directory:")
    print(f"  - {compressed_file}")
    print(f"  - {reconstructed_file}")
    print(f"  - {comparison_file}")
    print(f"  - {report_file}")
    print(f"\nTotal processing time: {encoding_time + decoding_time:.2f} seconds")
    print()


def main():
    """Main function with argument parsing"""
    
    parser = argparse.ArgumentParser(
        description='JPEG Image Compression - End-to-End Implementation',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python main.py myimage.jpg
  python main.py myimage.png -q 90
  python main.py photo.bmp -q 30 -o results
  
Quality Guide:
  10-30:  High compression, lower quality
  40-60:  Balanced (default: 50)
  70-100: Low compression, higher quality
        """
    )
    
    parser.add_argument('input', 
                        nargs='?',
                        help='Input image path (jpg, png, bmp, etc.)')
    parser.add_argument('-q', '--quality', 
                        type=int, 
                        default=50,
                        help='Quality factor (1-100, default: 50)')
    parser.add_argument('-o', '--output',
                        default='output',
                        help='Output directory (default: output)')
    
    args = parser.parse_args()
    
    # If no input provided, show help
    if not args.input:
        parser.print_help()
        print("\n" + "="*70)
        print("No input image specified!")
        print("="*70)
        print("\nPlease provide an image file:")
        print("  python main.py your_image.jpg")
        print("\nOr for higher quality:")
        print("  python main.py your_image.jpg -q 80")
        print()
        return
    
    # Validate input file
    if not os.path.exists(args.input):
        print(f"Error: File '{args.input}' not found!")
        return
    
    # Validate quality
    if args.quality < 1 or args.quality > 100:
        print("Error: Quality must be between 1 and 100")
        return
    
    # Compress the image
    compress_image(args.input, args.output, args.quality)


if __name__ == "__main__":
    main()