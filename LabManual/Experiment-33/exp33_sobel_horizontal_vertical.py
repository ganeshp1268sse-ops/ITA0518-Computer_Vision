import cv2
import numpy as np
import os

# Q33: Detect horizontal and vertical edges using Sobel operators and combine the gradients.
img = cv2.imread('cat.jpg', cv2.IMREAD_GRAYSCALE)
if img is None:
    raise FileNotFoundError('Input image not found: cat.jpg')

sobelx = cv2.Sobel(img, cv2.CV_64F, 1, 0, ksize=3)  # vertical edges (gradient in x)
sobely = cv2.Sobel(img, cv2.CV_64F, 0, 1, ksize=3)  # horizontal edges (gradient in y)

absx = cv2.convertScaleAbs(sobelx)
absy = cv2.convertScaleAbs(sobely)
combined = cv2.addWeighted(absx, 0.5, absy, 0.5, 0)
# also compute magnitude
mag = cv2.magnitude(sobelx, sobely)
mag = cv2.convertScaleAbs(mag)

print(f'Image size: {img.shape[1]}x{img.shape[0]}')
print(f'Sobel X non-zero pixels: {int((absx>0).sum())}')
print(f'Sobel Y non-zero pixels: {int((absy>0).sum())}')
print(f'Combined non-zero pixels: {int((combined>0).sum())}')

os.makedirs('output', exist_ok=True)
cv2.imwrite('output/sobel_x.jpg', absx)
cv2.imwrite('output/sobel_y.jpg', absy)
cv2.imwrite('output/sobel_combined.jpg', combined)
cv2.imwrite('output/sobel_magnitude.jpg', mag)

cv2.imshow('Original Grayscale', img)
cv2.imshow('Sobel X (vertical edges)', absx)
cv2.imshow('Sobel Y (horizontal edges)', absy)
cv2.imshow('Combined Gradients', combined)
cv2.waitKey(0)
cv2.destroyAllWindows()
