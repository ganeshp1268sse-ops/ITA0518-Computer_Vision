import cv2
import numpy as np
import os

# Q29: Apply erosion and dilation to a binary image using the same kernel and display both outputs.
img = cv2.imread('cat.jpg', cv2.IMREAD_GRAYSCALE)
if img is None:
    raise FileNotFoundError('Input image not found: cat.jpg')

_, binary = cv2.threshold(img, 127, 255, cv2.THRESH_BINARY)
kernel = np.ones((5, 5), np.uint8)

eroded = cv2.erode(binary, kernel, iterations=1)
dilated = cv2.dilate(binary, kernel, iterations=1)

print('Kernel: 5x5 ones (same for both)')
print(f'Binary white pixels : {int((binary>0).sum())}')
print(f'Eroded white pixels : {int((eroded>0).sum())}')
print(f'Dilated white pixels: {int((dilated>0).sum())}')

os.makedirs('output', exist_ok=True)
cv2.imwrite('output/eroded.png', eroded)
cv2.imwrite('output/dilated.png', dilated)

cv2.imshow('Binary', binary)
cv2.imshow('Erosion (same kernel)', eroded)
cv2.imshow('Dilation (same kernel)', dilated)
cv2.waitKey(0)
cv2.destroyAllWindows()
