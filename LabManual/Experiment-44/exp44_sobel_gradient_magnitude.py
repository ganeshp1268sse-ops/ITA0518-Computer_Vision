import cv2
import numpy as np
import os

# Q44: Calculate the combined gradient magnitude from horizontal and vertical Sobel responses and display the edge map.
img = cv2.imread('cat.jpg', cv2.IMREAD_GRAYSCALE)
if img is None:
    raise FileNotFoundError('Input image not found: cat.jpg')

sobelx = cv2.Sobel(img, cv2.CV_64F, 1, 0, ksize=3)
sobely = cv2.Sobel(img, cv2.CV_64F, 0, 1, ksize=3)

magnitude = cv2.magnitude(sobelx, sobely)
magnitude_u8 = cv2.convertScaleAbs(magnitude)

# optional threshold to get a clean edge map
_, edge_map = cv2.threshold(magnitude_u8, 50, 255, cv2.THRESH_BINARY)

print(f'Image size: {img.shape[1]}x{img.shape[0]}')
print(f'Gradient magnitude min/max: {magnitude.min():.2f} / {magnitude.max():.2f}')
print(f'Edge pixels (thresholded): {int((edge_map>0).sum())}')

os.makedirs('output', exist_ok=True)
cv2.imwrite('output/gradient_magnitude.jpg', magnitude_u8)
cv2.imwrite('output/edge_map.png', edge_map)

cv2.imshow('Original', img)
cv2.imshow('Gradient Magnitude', magnitude_u8)
cv2.imshow('Edge Map (thresholded)', edge_map)
cv2.waitKey(0)
cv2.destroyAllWindows()
