import cv2
import numpy as np
import os

# Q47: Implement affine and perspective mapping and compare their effects on image geometry.
img = cv2.imread('astronaut.jpg')
if img is None:
    raise FileNotFoundError('Input image not found: astronaut.jpg')
h, w = img.shape[:2]

# Affine: 3 points (preserves parallel lines)
src_a = np.float32([[0,0],[w-1,0],[0,h-1]])
dst_a = np.float32([[50,50],[w-100,30],[30,h-50]])
affine = cv2.warpAffine(img, cv2.getAffineTransform(src_a, dst_a), (w, h))

# Perspective: 4 points (can change parallelism)
src_p = np.float32([[0,0],[w-1,0],[w-1,h-1],[0,h-1]])
dst_p = np.float32([[50,50],[w-50,100],[w-30,h-30],[80,h-60]])
perspective = cv2.warpPerspective(img, cv2.getPerspectiveTransform(src_p, dst_p), (w, h))

print('Affine: maps 3 points, preserves parallel lines and ratios along lines.')
print('Perspective: maps 4 points, models viewpoint change; parallel lines may converge.')
print('Affine matrix:\n', cv2.getAffineTransform(src_a, dst_a))
print('Perspective matrix:\n', cv2.getPerspectiveTransform(src_p, dst_p))

os.makedirs('output', exist_ok=True)
cv2.imwrite('output/affine.jpg', affine)
cv2.imwrite('output/perspective.jpg', perspective)

cv2.imshow('Original', img)
cv2.imshow('Affine mapping', affine)
cv2.imshow('Perspective mapping', perspective)
cv2.waitKey(0)
cv2.destroyAllWindows()
