import cv2
import numpy as np
import os

# Q23: Apply morphological closing to fill small gaps and holes in a binary image.
img = cv2.imread('cat.jpg', cv2.IMREAD_GRAYSCALE)
if img is None:
    raise FileNotFoundError('Input image not found: cat.jpg')

_, binary = cv2.threshold(img, 127, 255, cv2.THRESH_BINARY)
# introduce small holes for demonstration
noisy = binary.copy()
noisy[100:110, 100:130] = 0
noisy[200:210, 200:230] = 0

kernel = np.ones((7, 7), np.uint8)
closed = cv2.morphologyEx(noisy, cv2.MORPH_CLOSE, kernel)

print(f'Foreground pixels (with holes): {int((noisy > 0).sum())}')
print(f'Foreground pixels (after closing): {int((closed > 0).sum())}')
print('Observation: Closing (dilation then erosion) fills small holes/gaps while preserving overall shape.')

os.makedirs('output', exist_ok=True)
cv2.imwrite('output/binary_with_holes.png', noisy)
cv2.imwrite('output/closed.png', closed)
cv2.imshow('Binary with holes', noisy)
cv2.imshow('After Closing', closed)
cv2.waitKey(0)
cv2.destroyAllWindows()
