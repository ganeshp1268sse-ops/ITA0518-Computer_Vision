import cv2
import numpy as np
import os

# Q38: Demonstrate affine and perspective transformations on the same image and compare the resulting outputs.
img = cv2.imread('astronaut.jpg')
if img is None:
    raise FileNotFoundError('Input image not found: astronaut.jpg')

h, w = img.shape[:2]

# Affine (3 points)
pts_src_a = np.float32([[50, 50], [200, 50], [50, 200]])
pts_dst_a = np.float32([[10, 100], [200, 50], [100, 250]])
M_aff = cv2.getAffineTransform(pts_src_a, pts_dst_a)
affine = cv2.warpAffine(img, M_aff, (w, h))

# Perspective (4 points)
pts_src_p = np.float32([[50, 50], [w-50, 30], [w-30, h-50], [70, h-30]])
pts_dst_p = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
M_persp = cv2.getPerspectiveTransform(pts_src_p, pts_dst_p)
persp = cv2.warpPerspective(img, M_persp, (w, h))

print('Affine matrix:\n', M_aff)
print('Perspective matrix:\n', M_persp)
print('Observation: Affine preserves parallelism (rotation/scale/shear). Perspective can rectify viewpoint (parallel lines may converge).')

os.makedirs('output', exist_ok=True)
cv2.imwrite('output/affine.jpg', affine)
cv2.imwrite('output/perspective.jpg', persp)

cv2.imshow('Original', img)
cv2.imshow('Affine', affine)
cv2.imshow('Perspective', persp)
cv2.waitKey(0)
cv2.destroyAllWindows()
