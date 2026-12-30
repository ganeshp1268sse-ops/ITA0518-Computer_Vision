import cv2
import numpy as np
import os

# Q2: Select a rectangular ROI, copy it and paste it at another location in the same image.
img = cv2.imread('astronaut.jpg')
if img is None:
    raise FileNotFoundError('Input image not found: astronaut.jpg')
original = img.copy()

# Source ROI: rows y1:y2, columns x1:x2
y1, y2, x1, x2 = 30, 170, 170, 290
roi = img[y1:y2, x1:x2].copy()
rh, rw = roi.shape[:2]
print('ROI size (W x H):', rw, 'x', rh)

# Destination top-left corner
dy, dx = 340, 370
img[dy:dy + rh, dx:dx + rw] = roi

# Verification
same_block = np.array_equal(img[dy:dy + rh, dx:dx + rw], roi)
mask = np.ones(img.shape[:2], bool)
mask[dy:dy + rh, dx:dx + rw] = False
rest_same = np.array_equal(img[mask], original[mask])
print('Pasted region matches source :', same_block)
print('Remaining image unchanged    :', rest_same)

marked = img.copy()
cv2.rectangle(marked, (x1, y1), (x2, y2), (0, 255, 0), 2)
cv2.rectangle(marked, (dx, dy), (dx + rw, dy + rh), (0, 0, 255), 2)

os.makedirs('output', exist_ok=True)
cv2.imwrite('output/roi_pasted.jpg', img)
print('Saved: output/roi_pasted.jpg')

cv2.imshow('Original Image', original)
cv2.imshow('Selected ROI', roi)
cv2.imshow('Modified Image (green=source, red=pasted)', marked)
cv2.waitKey(0)
cv2.destroyAllWindows()
