"""
Optimized JPEG Encoder - Uses fast DCT
"""

import numpy as np
from utils.dct import dct2d_fast  # Use fast DCT!
from utils.quantization import quantize, get_quantization_table
from utils.zigzag import zigzag_scan
from utils.huffman import HuffmanEncoder
from utils.rle import run_length_encode


class JPEGEncoder:
    def __init__(self, quality=50):
        self.quality = quality
        self.quantization_table = get_quantization_table(quality)
        self.huffman_encoder = HuffmanEncoder()
        
    def rgb_to_ycbcr(self, image):
        if len(image.shape) == 2:
            # For grayscale images, ensure we work in float32 to avoid
            # integer underflow/overflow during level shift and DCT.
            return image.astype(np.float32), None, None
            
        r, g, b = image[:, :, 0], image[:, :, 1], image[:, :, 2]
        y = 0.299 * r + 0.587 * g + 0.114 * b
        cb = 128 + (-0.168736 * r - 0.331264 * g + 0.5 * b)
        cr = 128 + (0.5 * r - 0.418688 * g - 0.081312 * b)
        
        return y.astype(np.float32), cb.astype(np.float32), cr.astype(np.float32)
    
    def level_shift(self, channel):
        return channel - 128
    
    def pad_image(self, channel):
        if channel is None:
            return None, 0, 0
            
        h, w = channel.shape
        new_h = ((h + 7) // 8) * 8
        new_w = ((w + 7) // 8) * 8
        
        padded = np.zeros((new_h, new_w), dtype=channel.dtype)
        padded[:h, :w] = channel
        
        return padded, h, w
    
    def split_into_blocks(self, channel):
        if channel is None:
            return []
            
        h, w = channel.shape
        blocks = []
        
        for i in range(0, h, 8):
            for j in range(0, w, 8):
                block = channel[i:i+8, j:j+8]
                blocks.append(block)
        
        return blocks
    
    def encode_blocks(self, blocks):
        """Use FAST DCT implementation"""
        encoded_blocks = []
        total = len(blocks)
        
        for idx, block in enumerate(blocks):
            if idx % 10000 == 0 and idx > 0:
                print(f"   Processed {idx}/{total} blocks ({100*idx/total:.1f}%)")
            
            # Use FAST DCT!
            dct_block = dct2d_fast(block)
            quantized = quantize(dct_block, self.quantization_table)
            zigzag = zigzag_scan(quantized)
            encoded_blocks.append(zigzag)
        
        return encoded_blocks
    
    def dpcm_encode_dc(self, blocks):
        if not blocks:
            return []
            
        result = []
        prev_dc = 0
        
        for block in blocks:
            dc = block[0]
            diff = int(dc - prev_dc)
            new_block = block.copy()
            new_block[0] = diff
            result.append(new_block)
            prev_dc = dc
        
        return result
    
    def rle_encode_ac(self, blocks):
        rle_blocks = []
        for block in blocks:
            ac_coeffs = block[1:]
            rle = run_length_encode(ac_coeffs)
            rle_blocks.append((int(block[0]), rle))
        return rle_blocks
    
    def huffman_encode(self, rle_blocks):
        dc_symbols = [dc for dc, _ in rle_blocks]
        ac_symbols = []
        
        for _, rle in rle_blocks:
            for run, value in rle:
                if run == 0 and value == 0:
                    ac_symbols.append((0, 0))
                else:
                    ac_symbols.append((run, value))
        
        dc_table, ac_table = self.huffman_encoder.build_tables(dc_symbols, ac_symbols)
        bitstream = self.huffman_encoder.encode(rle_blocks, dc_table, ac_table)
        
        return bitstream, dc_table, ac_table
    
    def encode(self, image):
        print("Step 1: RGB to YCbCr conversion...")
        y, cb, cr = self.rgb_to_ycbcr(image)
        
        print("Step 2: Level shifting...")
        y = self.level_shift(y)
        
        print("Step 3: Padding image...")
        y_padded, orig_h, orig_w = self.pad_image(y)
        
        print("Step 4: Splitting into 8x8 blocks...")
        blocks = self.split_into_blocks(y_padded)
        print(f"   Total blocks: {len(blocks)}")
        
        print("Step 5: DCT + Quantization + Zigzag (FAST MODE)...")
        encoded_blocks = self.encode_blocks(blocks)
        
        print("Step 6: DPCM encoding of DC coefficients...")
        dpcm_blocks = self.dpcm_encode_dc(encoded_blocks)
        
        print("Step 7: RLE encoding of AC coefficients...")
        rle_blocks = self.rle_encode_ac(dpcm_blocks)
        
        print("Step 8: Huffman encoding...")
        bitstream, dc_table, ac_table = self.huffman_encode(rle_blocks)
        
        encoded_data = {
            'bitstream': bitstream,
            'dc_table': dc_table,
            'ac_table': ac_table,
            'quantization_table': self.quantization_table,
            'height': orig_h,
            'width': orig_w,
            'padded_height': y_padded.shape[0],
            'padded_width': y_padded.shape[1],
            'quality': self.quality
        }
        # Include encoded (zigzag) blocks as a fallback to allow direct decode
        # without relying on Huffman/RLE correctness during debugging.
        encoded_data['encoded_blocks'] = encoded_blocks
        
        print("Encoding complete!")
        return encoded_data
