import cv2
import numpy as np
import os

# Q45: Perform grayscale conversion, edge detection and corner detection in sequence.
img = cv2.imread('chessboard.png')
if img is None:
    img = cv2.imread('cat.jpg')
if img is None:
    raise FileNotFoundError('Input image not found')

# 1. Grayscale conversion
gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
print('Step 1: Grayscale conversion done.')

# 2. Edge detection
edges = cv2.Canny(cv2.GaussianBlur(gray, (5,5), 1.0), 50, 150)
print(f'Step 2: Canny edge detection done. Edge pixels: {int((edges>0).sum())}')

# 3. Corner detection
gray_f = np.float32(gray)
dst = cv2.cornerHarris(gray_f, 2, 3, 0.04)
dst = cv2.dilate(dst, None)
corners = img.copy()
thresh = 0.01 * dst.max()
corners[dst > thresh] = [0, 0, 255]
print(f'Step 3: Harris corner detection done. Corner pixels: {int((dst>thresh).sum())}')

os.makedirs('output', exist_ok=True)
cv2.imwrite('output/gray.jpg', gray)
cv2.imwrite('output/edges.png', edges)
cv2.imwrite('output/corners.jpg', corners)

cv2.imshow('Grayscale', gray)
cv2.imshow('Edges (Canny)', edges)
cv2.imshow('Corners (Harris)', corners)
cv2.waitKey(0)
cv2.destroyAllWindows()
