import cv2
import numpy as np
import os

# Q35: Perform an affine transformation using three corresponding control points.
img = cv2.imread('astronaut.jpg')
if img is None:
    raise FileNotFoundError('Input image not found: astronaut.jpg')

h, w = img.shape[:2]
pts_src = np.float32([[50, 50], [200, 50], [50, 200]])
pts_dst = np.float32([[10, 100], [200, 50], [100, 250]])

M = cv2.getAffineTransform(pts_src, pts_dst)
affine = cv2.warpAffine(img, M, (w, h))

print('Source points:', pts_src.tolist())
print('Destination points:', pts_dst.tolist())
print('Affine matrix:\n', M)

os.makedirs('output', exist_ok=True)
cv2.imwrite('output/affine.jpg', affine)
print('Saved: output/affine.jpg')

# draw points for visualization
vis = img.copy()
for p in pts_src.astype(int):
    cv2.circle(vis, tuple(p), 5, (0, 255, 0), -1)
cv2.imshow('Original (source points in green)', vis)
cv2.imshow('Affine Transformed', affine)
cv2.waitKey(0)
cv2.destroyAllWindows()
