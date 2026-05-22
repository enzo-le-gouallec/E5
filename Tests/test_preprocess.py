import numpy as np
from PIL import Image
import sys, os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))

from app.app import preprocess_from_pil 



def test_preprocess_shape():
    img = Image.new("RGB", (600, 600), "red") 
    arr = preprocess_from_pil(img)

    assert arr.shape == (1, 224, 224, 3)
    assert arr.dtype == np.float32
    assert arr.max() <= 1.0 and arr.min() >= 0.0