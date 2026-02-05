"""
Huffman Coding for JPEG compression
"""

import numpy as np
from collections import Counter, defaultdict
import heapq


class HuffmanNode:
    """Node for Huffman tree"""
    def __init__(self, symbol=None, freq=0, left=None, right=None):
        self.symbol = symbol
        self.freq = freq
        self.left = left
        self.right = right
    
    def __lt__(self, other):
        return self.freq < other.freq


class HuffmanEncoder:
    """Huffman encoding for JPEG"""
    
    def build_huffman_tree(self, symbols):
        """
        Build Huffman tree from symbols
        
        Args:
            symbols: List of symbols
            
        Returns:
            Root of Huffman tree
        """
        if not symbols:
            return None
        
        # Count frequencies
        freq_dict = Counter(symbols)
        
        # Create leaf nodes
        heap = [HuffmanNode(symbol=sym, freq=freq) for sym, freq in freq_dict.items()]
        heapq.heapify(heap)
        
        # Build tree
        while len(heap) > 1:
            left = heapq.heappop(heap)
            right = heapq.heappop(heap)
            
            parent = HuffmanNode(freq=left.freq + right.freq, left=left, right=right)
            heapq.heappush(heap, parent)
        
        return heap[0] if heap else None
    
    def generate_codes(self, root):
        """
        Generate Huffman codes from tree
        
        Args:
            root: Root of Huffman tree
            
        Returns:
            Dictionary mapping symbols to codes
        """
        if root is None:
            return {}
        
        codes = {}
        
        def traverse(node, code):
            if node is None:
                return
            
            if node.symbol is not None:
                codes[node.symbol] = code if code else '0'
            else:
                traverse(node.left, code + '0')
                traverse(node.right, code + '1')
        
        traverse(root, '')
        return codes
    
    def build_tables(self, dc_symbols, ac_symbols):
        """
        Build Huffman tables for DC and AC coefficients
        
        Args:
            dc_symbols: List of DC coefficient values
            ac_symbols: List of (run, value) tuples for AC
            
        Returns:
            dc_table, ac_table (dictionaries)
        """
        # Build DC table
        dc_tree = self.build_huffman_tree(dc_symbols)
        dc_table = self.generate_codes(dc_tree)
        
        # Build AC table
        ac_tree = self.build_huffman_tree(ac_symbols)
        ac_table = self.generate_codes(ac_tree)
        
        return dc_table, ac_table
    
    def encode_value(self, value, code_table):
        """
        Encode a single value using Huffman table
        
        Args:
            value: Value to encode
            code_table: Huffman code table
            
        Returns:
            Binary string
        """
        if value in code_table:
            return code_table[value]
        else:
            # If symbol not in table, use a default code
            # This shouldn't happen in proper implementation
            return '0'
    
    def encode(self, rle_blocks, dc_table, ac_table):
        """
        Encode RLE blocks using Huffman coding
        
        Args:
            rle_blocks: List of (DC, RLE_AC) tuples
            dc_table: DC Huffman table
            ac_table: AC Huffman table
            
        Returns:
            Binary string (bitstream)
        """
        bitstream = ''
        
        for dc, rle in rle_blocks:
            # Encode DC coefficient
            bitstream += self.encode_value(dc, dc_table)
            
            # Encode AC coefficients
            for run, value in rle:
                symbol = (run, value)
                bitstream += self.encode_value(symbol, ac_table)
        
        return bitstream


class HuffmanDecoder:
    """Huffman decoding for JPEG"""
    
    def build_decode_tree(self, code_table):
        """
        Build decoding tree from code table
        
        Args:
            code_table: Dictionary mapping symbols to codes
            
        Returns:
            Root of decoding tree
        """
        root = HuffmanNode()
        
        for symbol, code in code_table.items():
            node = root
            for bit in code:
                if bit == '0':
                    if node.left is None:
                        node.left = HuffmanNode()
                    node = node.left
                else:
                    if node.right is None:
                        node.right = HuffmanNode()
                    node = node.right
            node.symbol = symbol
        
        return root
    
    def decode_symbol(self, bitstream, position, decode_tree):
        """
        Decode a single symbol from bitstream
        
        Args:
            bitstream: Binary string
            position: Current position in bitstream
            decode_tree: Decoding tree
            
        Returns:
            (symbol, new_position)
        """
        node = decode_tree
        
        while node.symbol is None and position < len(bitstream):
            bit = bitstream[position]
            position += 1
            
            if bit == '0':
                node = node.left
            else:
                node = node.right
            
            if node is None:
                break
        
        return (node.symbol if node else None), position
    
    def decode(self, bitstream, dc_table, ac_table, num_blocks):
        """
        Decode Huffman encoded bitstream
        
        Args:
            bitstream: Binary string
            dc_table: DC Huffman table
            ac_table: AC Huffman table
            num_blocks: Number of blocks to decode
            
        Returns:
            List of (DC, RLE_AC) tuples
        """
        dc_tree = self.build_decode_tree(dc_table)
        ac_tree = self.build_decode_tree(ac_table)
        
        rle_blocks = []
        position = 0
        
        for _ in range(num_blocks):
            # Decode DC coefficient
            dc, position = self.decode_symbol(bitstream, position, dc_tree)
            
            # Decode AC coefficients
            rle = []
            while position < len(bitstream):
                symbol, position = self.decode_symbol(bitstream, position, ac_tree)
                
                if symbol is None:
                    break
                
                rle.append(symbol)
                
                # Check for EOB
                if symbol == (0, 0):
                    break
            
            rle_blocks.append((dc, rle))
        
        return rle_blocks
