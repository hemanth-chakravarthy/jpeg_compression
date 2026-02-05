"""
JPEG File Writer
Creates JPEG file structure with markers and headers
"""

import struct
import numpy as np


class JPEGWriter:
    """
    Write JPEG file with proper structure:
    - SOI (Start of Image)
    - APP0 (JFIF Header)
    - DQT (Quantization Table)
    - SOF0 (Start of Frame)
    - DHT (Huffman Tables)
    - SOS (Start of Scan)
    - Compressed Image Data
    - EOI (End of Image)
    """
    
    # JPEG Markers
    SOI = 0xFFD8   # Start of Image
    EOI = 0xFFD9   # End of Image
    APP0 = 0xFFE0  # Application segment 0 (JFIF)
    DQT = 0xFFDB   # Define Quantization Table
    SOF0 = 0xFFC0  # Start of Frame (Baseline DCT)
    DHT = 0xFFC4   # Define Huffman Table
    SOS = 0xFFDA   # Start of Scan
    
    def __init__(self, filename):
        self.filename = filename
        self.data = bytearray()
    
    def write_marker(self, marker):
        """Write a 2-byte marker"""
        self.data.extend(struct.pack('>H', marker))
    
    def write_soi(self):
        """Write Start of Image marker"""
        self.write_marker(self.SOI)
    
    def write_eoi(self):
        """Write End of Image marker"""
        self.write_marker(self.EOI)
    
    def write_app0(self):
        """Write JFIF APP0 segment"""
        self.write_marker(self.APP0)
        
        # JFIF segment data
        jfif_data = bytearray()
        jfif_data.extend(b'JFIF\x00')  # Identifier
        jfif_data.extend(struct.pack('>BB', 1, 1))  # Version 1.1
        jfif_data.append(0)  # Density units (0 = no units)
        jfif_data.extend(struct.pack('>HH', 1, 1))  # X and Y density
        jfif_data.extend(struct.pack('>BB', 0, 0))  # Thumbnail size
        
        # Length (including length field itself)
        length = len(jfif_data) + 2
        self.data.extend(struct.pack('>H', length))
        self.data.extend(jfif_data)
    
    def write_dqt(self, quantization_table):
        """Write Define Quantization Table segment"""
        self.write_marker(self.DQT)
        
        # DQT segment data
        dqt_data = bytearray()
        dqt_data.append(0)  # Precision (0 = 8-bit) and Table ID (0)
        
        # Write table in zigzag order (for compatibility)
        for row in quantization_table:
            for val in row:
                dqt_data.append(int(val))
        
        # Length
        length = len(dqt_data) + 2
        self.data.extend(struct.pack('>H', length))
        self.data.extend(dqt_data)
    
    def write_sof0(self, height, width):
        """Write Start of Frame segment"""
        self.write_marker(self.SOF0)
        
        # SOF0 segment data
        sof_data = bytearray()
        sof_data.append(8)  # Precision (8 bits)
        sof_data.extend(struct.pack('>H', height))  # Height
        sof_data.extend(struct.pack('>H', width))   # Width
        sof_data.append(1)  # Number of components (1 for grayscale)
        
        # Component specification (ID, sampling, quantization table)
        sof_data.append(1)  # Component ID
        sof_data.append(0x11)  # Sampling factors (1x1)
        sof_data.append(0)  # Quantization table ID
        
        # Length
        length = len(sof_data) + 2
        self.data.extend(struct.pack('>H', length))
        self.data.extend(sof_data)
    
    def write_dht(self, huffman_table, table_class, table_id):
        """
        Write Define Huffman Table segment
        
        Args:
            huffman_table: Dictionary mapping symbols to codes
            table_class: 0 for DC, 1 for AC
            table_id: Table identifier
        """
        self.write_marker(self.DHT)
        
        # Organize codes by length
        codes_by_length = {}
        for symbol, code in huffman_table.items():
            length = len(code)
            if length not in codes_by_length:
                codes_by_length[length] = []
            codes_by_length[length].append((symbol, code))
        
        # DHT segment data
        dht_data = bytearray()
        dht_data.append((table_class << 4) | table_id)  # Table class and ID
        
        # Write number of codes for each length (1-16)
        for i in range(1, 17):
            count = len(codes_by_length.get(i, []))
            dht_data.append(count)
        
        # Write symbols
        for i in range(1, 17):
            if i in codes_by_length:
                for symbol, _ in sorted(codes_by_length[i], key=lambda x: x[1]):
                    # Encode symbol as bytes
                    if isinstance(symbol, tuple):
                        # AC coefficient (run, value)
                        run, value = symbol
                        dht_data.append((run << 4) | (abs(value).bit_length()))
                    else:
                        # DC coefficient
                        dht_data.append(abs(symbol).bit_length())
        
        # Length
        length = len(dht_data) + 2
        self.data.extend(struct.pack('>H', length))
        self.data.extend(dht_data)
    
    def write_sos(self):
        """Write Start of Scan segment"""
        self.write_marker(self.SOS)
        
        # SOS segment data
        sos_data = bytearray()
        sos_data.append(1)  # Number of components
        sos_data.append(1)  # Component ID
        sos_data.append(0x00)  # DC and AC table IDs
        sos_data.extend(struct.pack('>BBB', 0, 63, 0))  # Start, end, approx
        
        # Length
        length = len(sos_data) + 2
        self.data.extend(struct.pack('>H', length))
        self.data.extend(sos_data)
    
    def write_scan_data(self, bitstream):
        """
        Write compressed image data
        
        Args:
            bitstream: Binary string of encoded data
        """
        # Convert bitstream to bytes
        # Pad to byte boundary
        padding = (8 - len(bitstream) % 8) % 8
        bitstream += '0' * padding
        
        # Convert to bytes
        for i in range(0, len(bitstream), 8):
            byte = int(bitstream[i:i+8], 2)
            self.data.append(byte)
            
            # Byte stuffing: insert 0x00 after 0xFF
            if byte == 0xFF:
                self.data.append(0x00)
    
    def write_file(self, encoded_data):
        """
        Write complete JPEG file
        
        Args:
            encoded_data: Dictionary with all encoded information
        """
        self.write_soi()
        self.write_app0()
        self.write_dqt(encoded_data['quantization_table'])
        self.write_sof0(encoded_data['height'], encoded_data['width'])
        self.write_dht(encoded_data['dc_table'], 0, 0)  # DC table
        self.write_dht(encoded_data['ac_table'], 1, 0)  # AC table
        self.write_sos()
        self.write_scan_data(encoded_data['bitstream'])
        self.write_eoi()
        
        # Write to file
        with open(self.filename, 'wb') as f:
            f.write(self.data)
        
        return len(self.data)
