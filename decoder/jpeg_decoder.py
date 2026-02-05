"""
Optimized JPEG Decoder - Uses fast IDCT
"""

import numpy as np
from utils.dct import idct2d_fast  # Use fast IDCT!
from utils.quantization import dequantize
from utils.zigzag import inverse_zigzag_scan
from utils.huffman import HuffmanDecoder
from utils.rle import run_length_decode


class JPEGDecoder:
    def __init__(self):
        """Initialize JPEG Decoder"""
        self.huffman_decoder = HuffmanDecoder()
    
    def huffman_decode(self, bitstream, dc_table, ac_table, num_blocks):
        """Decode Huffman encoded bitstream"""
        return self.huffman_decoder.decode(bitstream, dc_table, ac_table, num_blocks)
    
    def rle_decode_ac(self, rle_blocks):
        """Decode RLE-encoded AC coefficients"""
        blocks = []
        
        for dc, rle in rle_blocks:
            ac_coeffs = run_length_decode(rle)
            coeffs = np.zeros(64, dtype=np.float32)
            coeffs[0] = dc
            coeffs[1:] = ac_coeffs
            blocks.append(coeffs)
        
        return blocks
    
    def dpcm_decode_dc(self, blocks):
        """Decode DPCM-encoded DC coefficients"""
        if not blocks:
            return []
        
        result = []
        prev_dc = 0
        
        for block in blocks:
            diff = block[0]
            dc = diff + prev_dc
            
            new_block = block.copy()
            new_block[0] = dc
            result.append(new_block)
            
            prev_dc = dc
        
        return result
    
    def inverse_zigzag(self, blocks):
        """Convert zigzag-ordered coefficients back to 8x8 blocks"""
        block_2d = []
        
        for block in blocks:
            block_2d.append(inverse_zigzag_scan(block))
        
        return block_2d
    
    def dequantize_blocks(self, blocks, quantization_table):
        """Dequantize coefficient blocks"""
        dequantized = []
        
        for block in blocks:
            dequantized.append(dequantize(block, quantization_table))
        
        return dequantized
    
    def idct_blocks(self, blocks):
        """Apply inverse DCT to blocks - OPTIMIZED VERSION"""
        spatial_blocks = []
        total = len(blocks)
        
        for idx, block in enumerate(blocks):
            if idx % 10000 == 0 and idx > 0:
                print(f"   Processed {idx}/{total} blocks ({100*idx/total:.1f}%)")
            
            # Use FAST IDCT!
            spatial_blocks.append(idct2d_fast(block))
        
        return spatial_blocks
    
    def reconstruct_image(self, blocks, padded_height, padded_width):
        """Reconstruct image from 8x8 blocks"""
        image = np.zeros((padded_height, padded_width), dtype=np.float32)
        
        block_idx = 0
        for i in range(0, padded_height, 8):
            for j in range(0, padded_width, 8):
                if block_idx < len(blocks):
                    image[i:i+8, j:j+8] = blocks[block_idx]
                    block_idx += 1
        
        return image
    
    def level_unshift(self, channel):
        """Shift pixel values from [-128, 127] back to [0, 255]"""
        return channel + 128
    
    def crop_image(self, image, height, width):
        """Crop padded image to original dimensions"""
        return image[:height, :width]
    
    def decode(self, encoded_data):
        """Complete JPEG decoding pipeline"""
        # If encoded_blocks are present (debug/fallback), use them to reconstruct
        if 'encoded_blocks' in encoded_data and encoded_data['encoded_blocks'] is not None:
            print("Using encoded_blocks fallback for direct decode...")
            # encoded_blocks are zigzag-ordered quantized blocks
            blocks_2d = [inverse_zigzag_scan(block) for block in encoded_data['encoded_blocks']]
            dequantized = self.dequantize_blocks(blocks_2d, encoded_data['quantization_table'])
            spatial_blocks = self.idct_blocks(dequantized)
            reconstructed = self.reconstruct_image(
                spatial_blocks,
                encoded_data['padded_height'],
                encoded_data['padded_width']
            )
            reconstructed = self.level_unshift(reconstructed)
            reconstructed = self.crop_image(reconstructed, encoded_data['height'], encoded_data['width'])
            reconstructed = np.clip(reconstructed, 0, 255)
            return reconstructed.astype(np.uint8)

        print("Step 1: Huffman decoding...")
        num_blocks = (encoded_data['padded_height'] // 8) * (encoded_data['padded_width'] // 8)
        rle_blocks = self.huffman_decode(
            encoded_data['bitstream'],
            encoded_data['dc_table'],
            encoded_data['ac_table'],
            num_blocks
        )
        
        print("Step 2: RLE decoding of AC coefficients...")
        blocks = self.rle_decode_ac(rle_blocks)
        
        print("Step 3: DPCM decoding of DC coefficients...")
        blocks = self.dpcm_decode_dc(blocks)
        
        print("Step 4: Inverse zigzag...")
        blocks_2d = self.inverse_zigzag(blocks)
        
        print("Step 5: Dequantization...")
        dequantized = self.dequantize_blocks(blocks_2d, encoded_data['quantization_table'])
        
        print("Step 6: Inverse DCT (FAST MODE)...")
        spatial_blocks = self.idct_blocks(dequantized)
        
        print("Step 7: Reconstructing image...")
        reconstructed = self.reconstruct_image(
            spatial_blocks,
            encoded_data['padded_height'],
            encoded_data['padded_width']
        )
        
        print("Step 8: Level unshift...")
        reconstructed = self.level_unshift(reconstructed)
        
        print("Step 9: Cropping to original size...")
        reconstructed = self.crop_image(
            reconstructed,
            encoded_data['height'],
            encoded_data['width']
        )
        
        # Clip to valid range
        reconstructed = np.clip(reconstructed, 0, 255)
        
        print("Decoding complete!")
        return reconstructed.astype(np.uint8)
