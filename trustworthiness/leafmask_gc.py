import numpy as np, cv2
from scipy import ndimage
def leafmask_gc(im):
    """GrabCut segmentation initialised with a 4-pixel border as background; plant pixels
    (green/yellow/brown hue with some saturation) seed the foreground."""
    img = cv2.cvtColor(im, cv2.COLOR_RGB2BGR)
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    h, s, v = hsv[..., 0].astype(int), hsv[..., 1].astype(int), hsv[..., 2].astype(int)
    mask = np.full(im.shape[:2], cv2.GC_PR_BGD, np.uint8)
    plant = (h >= 10) & (h <= 95) & (s > 60) & (v > 25)     # OpenCV hue 0-179: ~20-190 degrees
    mask[plant] = cv2.GC_PR_FGD
    b = 4
    edge = np.zeros_like(mask, bool); edge[:b] = edge[-b:] = True; edge[:, :b] = edge[:, -b:] = True
    mask[edge & ~plant] = cv2.GC_BGD
    bgd, fgd = np.zeros((1, 65)), np.zeros((1, 65))
    try:
        cv2.grabCut(img, mask, None, bgd, fgd, 5, cv2.GC_INIT_WITH_MASK)
    except cv2.error:
        pass
    m = (mask == cv2.GC_FGD) | (mask == cv2.GC_PR_FGD)
    m = ndimage.binary_opening(m, iterations=2); m = ndimage.binary_fill_holes(m)
    lab, n = ndimage.label(m)
    if n > 1: m = lab == (np.argmax(ndimage.sum(m, lab, range(1, n + 1))) + 1)
    return m
