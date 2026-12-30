import cv2
import numpy as np
import os

# Q42: Rotate, scale or shear an image using an affine transformation matrix.
img = cv2.imread('cat.jpg')
if img is None:
    raise FileNotFoundError('Input image not found: cat.jpg')

h, w = img.shape[:2]

# Rotation + scale about center
center = (w // 2, h // 2)
M_rot = cv2.getRotationMatrix2D(center, angle=30, scale=0.8)
rotated_scaled = cv2.warpAffine(img, M_rot, (w, h))

# Shear (affine)
pts_src = np.float32([[0,0], [w-1,0], [0,h-1]])
pts_dst = np.float32([[0,0], [int(0.8*w), int(0.2*h)], [int(0.2*w), h-1]])
M_shear = cv2.getAffineTransform(pts_src, pts_dst)
sheared = cv2.warpAffine(img, M_shear, (w, h))

print('Rotation+Scale matrix:\n', M_rot)
print('Shear matrix:\n', M_shear)

os.makedirs('output', exist_ok=True)
cv2.imwrite('output/rotated_scaled.jpg', rotated_scaled)
cv2.imwrite('output/sheared.jpg', sheared)

cv2.imshow('Original', img)
cv2.imshow('Rotated + Scaled (30deg, 0.8x)', rotated_scaled)
cv2.imshow('Sheared', sheared)
cv2.waitKey(0)
cv2.destroyAllWindows()
