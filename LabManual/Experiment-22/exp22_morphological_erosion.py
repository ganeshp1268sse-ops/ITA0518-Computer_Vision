import cv2
import numpy as np
import os

# Q22: Implement morphological erosion and display the changes in foreground size and object boundaries.
img = cv2.imread('cat.jpg', cv2.IMREAD_GRAYSCALE)
if img is None:
    raise FileNotFoundError('Input image not found: cat.jpg')

_, binary = cv2.threshold(img, 127, 255, cv2.THRESH_BINARY)
kernel = np.ones((5, 5), np.uint8)
eroded = cv2.erode(binary, kernel, iterations=1)

print(f'Foreground pixels (before erosion): {int((binary > 0).sum())}')
print(f'Foreground pixels (after erosion) : {int((eroded > 0).sum())}')
print(f'Pixel reduction: {int((binary > 0).sum()) - int((eroded > 0).sum())}')
print('Observation: Erosion shrinks foreground regions and removes thin protrusions/boundaries.')

os.makedirs('output', exist_ok=True)
cv2.imwrite('output/binary.png', binary)
cv2.imwrite('output/eroded.png', eroded)
cv2.imshow('Binary', binary)
cv2.imshow('Eroded', eroded)
cv2.waitKey(0)
cv2.destroyAllWindows()
