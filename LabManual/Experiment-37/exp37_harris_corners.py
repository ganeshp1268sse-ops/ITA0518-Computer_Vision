import cv2
import numpy as np
import os

# Q37: Implement Harris corner detection and mark the detected corners on the original image.
img = cv2.imread('chessboard.png')
if img is None:
    # fallback to cat.jpg if chessboard not present
    img = cv2.imread('cat.jpg')
if img is None:
    raise FileNotFoundError('Input image not found (chessboard.png or cat.jpg)')

gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
gray_f = np.float32(gray)

dst = cv2.cornerHarris(gray_f, blockSize=2, ksize=3, k=0.04)
dst = cv2.dilate(dst, None)

out = img.copy()
threshold = 0.01 * dst.max()
out[dst > threshold] = [0, 0, 255]
count = int((dst > threshold).sum())
print(f'Image size: {img.shape[1]}x{img.shape[0]}')
print(f'Harris threshold: {threshold:.6f}')
print(f'Corner pixels marked: {count}')

os.makedirs('output', exist_ok=True)
cv2.imwrite('output/harris_corners.jpg', out)
print('Saved: output/harris_corners.jpg')

cv2.imshow('Original', img)
cv2.imshow('Harris Corners (red)', out)
cv2.waitKey(0)
cv2.destroyAllWindows()
