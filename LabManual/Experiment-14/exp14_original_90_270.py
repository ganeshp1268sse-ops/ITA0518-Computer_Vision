import cv2
import numpy as np
import os

# Q14: Display the original image alongside its 90° and 270° rotated versions.
img = cv2.imread('cat.jpg')
if img is None:
    raise FileNotFoundError('Input image not found: cat.jpg')

rot_90 = cv2.rotate(img, cv2.ROTATE_90_CLOCKWISE)
rot_270 = cv2.rotate(img, cv2.ROTATE_90_COUNTERCLOCKWISE)

for name, im in [('Original', img), ('90 deg', rot_90), ('270 deg', rot_270)]:
    h, w = im.shape[:2]
    print(f'{name:10s}: {w} x {h} (W x H)')

os.makedirs('output', exist_ok=True)
cv2.imwrite('output/rot_90.jpg', rot_90)
cv2.imwrite('output/rot_270.jpg', rot_270)

# side-by-side display (resize to same height for viewing)
def fit_h(im, H):
    h, w = im.shape[:2]
    s = H / h
    return cv2.resize(im, (int(w*s), H))
H = 300
combo = np.hstack([fit_h(img,H), fit_h(rot_90,H), fit_h(rot_270,H)])
cv2.imwrite('output/original_90_270.jpg', combo)
print('Saved outputs to output/')

cv2.imshow('Original', img)
cv2.imshow('Rotated 90 deg Clockwise', rot_90)
cv2.imshow('Rotated 270 deg Clockwise', rot_270)
cv2.imshow('Original | 90 | 270', combo)
cv2.waitKey(0)
cv2.destroyAllWindows()
