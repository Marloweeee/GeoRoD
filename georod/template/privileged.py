"""Teacher-only spatial information (Eqs. 7–8)."""
import math


def teacher_image(image, box, cfg):
    import numpy as np
    from PIL import Image

    image = image.convert("RGB")
    w, h = image.size
    x0, y0, x1, y1 = [x * dim / 1000 for x, dim in zip(box, (w, h, w, h))]
    cx, cy = (x0+x1)/2, (y0+y1)/2
    width, height = x1-x0, y1-y0
    # Evaluate H at pixel centers. Only the teacher sees the modified RGB array.
    yy, xx = np.ogrid[:h, :w]
    dx, dy = abs(xx+.5-cx), abs(yy+.5-cy)
    sigma = max(1.5*max(width, height), math.sqrt(.1)*min(w, h))
    factor = 1.0 + cfg.eta*np.exp(-(dx*dx+dy*dy)/(2*sigma*sigma))
    rgb = np.asarray(image, dtype=np.float32)*factor[:, :, None]
    return Image.fromarray(np.clip(np.rint(rgb), 0, 255).astype(np.uint8))
