# JPEG Image Compression - End-to-End Implementation

## Overview
This project implements the complete JPEG image compression algorithm from scratch, including both encoder and decoder, without using built-in JPEG libraries.

## Project Structure
```
jpeg_compression/
├── encoder/
│   ├── __init__.py
│   └── jpeg_encoder.py          # Main encoder implementation
├── decoder/
│   ├── __init__.py
│   └── jpeg_decoder.py          # Main decoder implementation
├── utils/
│   ├── __init__.py
│   ├── dct.py                   # DCT/IDCT implementation
│   ├── quantization.py          # Quantization tables and functions
│   ├── zigzag.py                # Zigzag scan ordering
│   ├── rle.py                   # Run-Length Encoding
│   ├── huffman.py               # Huffman coding
│   ├── jpeg_file.py             # JPEG file writer with markers
│   └── metrics.py               # Performance evaluation
├── input/                       # Input images directory
├── output/                      # Output files directory
├── main.py                      # Main execution script
└── README.md                    # This file
```

## Features

### Encoder Pipeline
1. **RGB to YCbCr Conversion** - Color space transformation
2. **Level Shifting** - Shift pixel values from [0,255] to [-128,127]
3. **Block Formation** - Split image into 8×8 blocks with padding
4. **2D DCT** - Discrete Cosine Transform implementation
5. **Quantization** - Using standard JPEG quantization tables
6. **Zigzag Ordering** - Reorder coefficients for better compression
7. **DPCM** - Differential Pulse Code Modulation for DC coefficients
8. **RLE** - Run-Length Encoding for AC coefficients
9. **Huffman Coding** - Entropy coding for final compression

### Decoder Pipeline
1. **Huffman Decoding** - Decompress bitstream
2. **RLE Decoding** - Reconstruct AC coefficients
3. **DPCM Decoding** - Reconstruct DC coefficients
4. **Inverse Zigzag** - Restore 8×8 block structure
5. **Dequantization** - Reverse quantization
6. **Inverse DCT** - Transform to spatial domain
7. **Image Reconstruction** - Combine blocks
8. **Level Unshift** - Restore pixel range to [0,255]
9. **Cropping** - Remove padding

### JPEG File Structure
- **SOI** - Start of Image marker
- **APP0** - JFIF header
- **DQT** - Quantization tables
- **SOF0** - Start of frame (baseline DCT)
- **DHT** - Huffman tables (DC and AC)
- **SOS** - Start of scan
- **Compressed Image Data** - Encoded bitstream
- **EOI** - End of Image marker

## Installation

### Requirements
```bash
pip install numpy pillow matplotlib
```

### Python Version
- Python 3.7 or higher

## Usage

### Basic Usage
```bash
python main.py
```

### Custom Image
```python
from encoder.jpeg_encoder import JPEGEncoder
from decoder.jpeg_decoder import JPEGDecoder
from PIL import Image
import numpy as np

# Load image
image = np.array(Image.open("your_image.png").convert('L'))

# Encode
encoder = JPEGEncoder(quality=50)
encoded_data = encoder.encode(image)

# Decode
decoder = JPEGDecoder()
reconstructed = decoder.decode(encoded_data)

# Save
Image.fromarray(reconstructed).save("reconstructed.png")
```

### Adjusting Quality
```python
# Higher quality (less compression)
encoder = JPEGEncoder(quality=90)

# Lower quality (more compression)
encoder = JPEGEncoder(quality=10)
```

## Performance Metrics

The implementation calculates:
- **Compression Ratio** - Original size / Compressed size
- **Space Saving** - Percentage reduction in file size
- **MSE** - Mean Squared Error
- **PSNR** - Peak Signal-to-Noise Ratio (dB)

## Algorithm Details

### DCT Implementation
Two implementations provided:
1. **Standard DCT** - Using mathematical definition
2. **Fast DCT** - Using matrix multiplication (faster)

### Quantization
- Uses standard JPEG luminance quantization table
- Quality factor scales the quantization table
- Higher quality = less quantization = better image quality

### Huffman Coding
- Builds optimal prefix-free codes
- Separate tables for DC and AC coefficients
- Dynamic table generation based on input statistics

### Run-Length Encoding
- Encodes sequences of zeros in AC coefficients
- Special EOB (End of Block) marker
- ZRL (Zero Run Length) for runs > 15 zeros

## Testing

The project includes comprehensive testing at each stage:
1. DCT/IDCT round-trip verification
2. Quantization/dequantization checks
3. Zigzag/inverse zigzag validation
4. RLE encoding/decoding tests
5. Huffman encoding/decoding verification
6. End-to-end compression/decompression

## Expected Results

For a 100 MB grayscale image with quality=50:
- **Compressed Size**: ~10 MB
- **Compression Ratio**: ~10:1
- **PSNR**: 30-40 dB (good quality)
- **Space Saving**: ~90%

## Limitations

1. **Grayscale Only** - Currently processes only Y channel
2. **No Chroma Subsampling** - Optional feature not implemented
3. **Baseline JPEG** - Progressive JPEG not supported
4. **Single Component** - No color (YCbCr) compression yet

## Bonus Features (Optional)

### Implemented
- Adjustable quality factor
- Performance metrics (PSNR, MSE)
- Visual comparison output

### Can Be Added
- Chroma subsampling (4:2:0, 4:2:2)
- Full color (YCbCr) support
- Comparison with standard JPEG
- Artifact analysis visualization

## Output Files

After running the program:
- `compressed.jpg` - JPEG file with proper structure
- `reconstructed.png` - Decoded image
- `comparison.png` - Side-by-side visualization
- `performance_report.txt` - Detailed metrics
- `encoded_data.pkl` - Serialized encoding data

## References

1. JPEG Standard (ITU-T T.81 | ISO/IEC 10918-1)
2. "JPEG: Still Image Data Compression Standard"
3. Wallace, G. K. (1992). "The JPEG Still Picture Compression Standard"

## Author
JPEG Compression Implementation for CSE UG4, IIIT Sri City

## License
Educational use only - Assignment submission

## Notes

- This is a complete implementation from scratch
- No built-in JPEG libraries used (cv2.imwrite, PIL JPEG save, etc.)
- All algorithms implemented manually
- Suitable for learning and understanding JPEG compression
- Performance optimized for clarity over speed
