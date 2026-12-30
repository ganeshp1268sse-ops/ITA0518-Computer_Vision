import cv2
import numpy as np
import os

# Q32: Image-processing pipeline that uses smoothing, thresholding and morphology to isolate an object.
img = cv2.imread('cat.jpg')
if img is None:
    raise FileNotFoundError('Input image not found: cat.jpg')

gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
# 1. Smoothing
blur = cv2.GaussianBlur(gray, (5, 5), 0)
# 2. Thresholding (Otsu)
ret, thresh = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
# 3. Morphology (close then open) to clean mask
kernel = np.ones((5, 5), np.uint8)
closed = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, kernel, iterations=2)
opened = cv2.morphologyEx(closed, cv2.MORPH_OPEN, kernel, iterations=1)

# Isolate object
isolated = cv2.bitwise_and(img, img, mask=opened)

print(f'Otsu threshold: {ret}')
print(f'Mask white pixels: {int((opened>0).sum())} / {opened.size}')
print('Pipeline: Grayscale -> Gaussian Blur -> Otsu Threshold -> Closing -> Opening -> Masked object')

os.makedirs('output', exist_ok=True)
cv2.imwrite('output/blur.jpg', blur)
cv2.imwrite('output/threshold.png', thresh)
cv2.imwrite('output/mask_clean.png', opened)
cv2.imwrite('output/isolated.jpg', isolated)

cv2.imshow('Original', img)
cv2.imshow('Smoothed', blur)
cv2.imshow('Thresholded', thresh)
cv2.imshow('Morphology Cleaned Mask', opened)
cv2.imshow('Isolated Object', isolated)
cv2.waitKey(0)
cv2.destroyAllWindows()
