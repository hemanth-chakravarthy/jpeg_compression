import sys, os
import numpy as np
# Ensure local package modules can be imported
sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from importlib import util
from PIL import Image

# Dynamically load encoder and decoder modules to avoid import issues
def load_module_from(path, name):
	spec = util.spec_from_file_location(name, os.path.join(os.path.dirname(__file__), path))
	mod = util.module_from_spec(spec)
	spec.loader.exec_module(mod)
	return mod

enc_mod = load_module_from('encoder/jpeg_encoder.py', 'jpeg_encoder')
dec_mod = load_module_from('decoder/jpeg_decoder.py', 'jpeg_decoder')

JPEGEncoder = enc_mod.JPEGEncoder
JPEGDecoder = dec_mod.JPEGDecoder

# Create a test image: 256x256 gradient
h, w = 256, 256
img = np.tile(np.linspace(0, 255, w, dtype=np.uint8), (h, 1))
Image.fromarray(img).save('input/test_gradient.png')

encoder = JPEGEncoder(quality=80)
enc = encoder.encode(img)

decoder = JPEGDecoder()
rec = decoder.decode(enc)

# Save results
Image.fromarray(rec).save('output/rec_test_gradient.png')

# Compute MSE and PSNR
mse = np.mean((img.astype(np.float32) - rec.astype(np.float32))**2)
psnr = 10 * np.log10(255**2 / mse) if mse>0 else float('inf')
print('MSE:', mse)
print('PSNR:', psnr)
