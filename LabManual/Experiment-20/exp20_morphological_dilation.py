import cv2
import numpy as np
import os

# Q20: Apply morphological dilation to a binary image using a suitable structuring element and save the result.
img = cv2.imread('cat.jpg', cv2.IMREAD_GRAYSCALE)
if img is None:
    raise FileNotFoundError('Input image not found: cat.jpg')

_, binary = cv2.threshold(img, 127, 255, cv2.THRESH_BINARY)

kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
dilated = cv2.dilate(binary, kernel, iterations=1)

print(f'Image size: {img.shape[1]}x{img.shape[0]}')
print(f'Kernel: 5x5 rectangular')
print(f'Foreground pixels (before): {int((binary > 0).sum())}')
print(f'Foreground pixels (after) : {int((dilated > 0).sum())}')

os.makedirs('output', exist_ok=True)
cv2.imwrite('output/binary.png', binary)
cv2.imwrite('output/dilated.png', dilated)
print('Saved: output/binary.png, output/dilated.png')

cv2.imshow('Binary Image', binary)
cv2.imshow('Dilated Image', dilated)
cv2.waitKey(0)
cv2.destroyAllWindows()
