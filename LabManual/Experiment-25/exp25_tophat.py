import cv2
import numpy as np
import os

# Q25: Implement the top-hat morphological transformation to highlight small bright details in an image.
img = cv2.imread('cat.jpg', cv2.IMREAD_GRAYSCALE)
if img is None:
    raise FileNotFoundError('Input image not found: cat.jpg')

kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (15, 15))
tophat = cv2.morphologyEx(img, cv2.MORPH_TOPHAT, kernel)

print(f'Image size: {img.shape[1]}x{img.shape[0]}')
print(f'Kernel: 15x15 rectangular')
print('Observation: Top-hat (original - opening) highlights small bright details smaller than the kernel.')

os.makedirs('output', exist_ok=True)
cv2.imwrite('output/tophat.png', tophat)
cv2.imshow('Original Grayscale', img)
cv2.imshow('Top-hat Result', tophat)
cv2.waitKey(0)
cv2.destroyAllWindows()
