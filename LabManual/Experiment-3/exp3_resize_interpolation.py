import cv2
import numpy as np
import os

# Q3: Resize an image using nearest-neighbour, bilinear and bicubic interpolation.
# Display and compare the results.
img = cv2.imread('cat.jpg')
if img is None:
    raise FileNotFoundError('Input image not found: cat.jpg')

h, w = img.shape[:2]
print(f'Original size : {w} x {h} (W x H)')

new_w, new_h = w * 2, h * 2
nearest = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_NEAREST)
bilinear = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
bicubic = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_CUBIC)

for name, out in [('Nearest-neighbour', nearest), ('Bilinear', bilinear), ('Bicubic', bicubic)]:
    oh, ow = out.shape[:2]
    print(f'{name:18s}: {ow} x {oh} (W x H)')

# Zoomed crops for visual comparison
y, x, s = 180, 250, 180
crops = []
for out, label in [(nearest, 'NEAREST'), (bilinear, 'BILINEAR'), (bicubic, 'BICUBIC')]:
    c = out[y:y + s, x:x + s].copy()
    cv2.putText(c, label, (8, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
    crops.append(c)
comparison = np.hstack(crops)

os.makedirs('output', exist_ok=True)
cv2.imwrite('output/nearest.jpg', nearest)
cv2.imwrite('output/bilinear.jpg', bilinear)
cv2.imwrite('output/bicubic.jpg', bicubic)
cv2.imwrite('output/interpolation_comparison.jpg', comparison)
print('Saved outputs to output/ folder')

cv2.imshow('Original', img)
cv2.imshow('Nearest-neighbour (2x)', nearest)
cv2.imshow('Bilinear (2x)', bilinear)
cv2.imshow('Bicubic (2x)', bicubic)
cv2.imshow('Zoomed comparison (Nearest | Bilinear | Bicubic)', comparison)
cv2.waitKey(0)
cv2.destroyAllWindows()
