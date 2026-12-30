import cv2
import numpy as np
import os

# Q36: Apply perspective transformation using four selected points and display the rectified image.
img = cv2.imread('astronaut.jpg')
if img is None:
    raise FileNotFoundError('Input image not found: astronaut.jpg')

h, w = img.shape[:2]
# Four source points (a skewed quadrilateral) and destination rectangle
pts_src = np.float32([[50, 50], [w-50, 30], [w-30, h-50], [70, h-30]])
pts_dst = np.float32([[0, 0], [w, 0], [w, h], [0, h]])

M = cv2.getPerspectiveTransform(pts_src, pts_dst)
warped = cv2.warpPerspective(img, M, (w, h))

print('Source points:\n', pts_src)
print('Destination points:\n', pts_dst)

os.makedirs('output', exist_ok=True)
cv2.imwrite('output/perspective_rectified.jpg', warped)
print('Saved: output/perspective_rectified.jpg')

vis = img.copy()
for p in pts_src.astype(int):
    cv2.circle(vis, tuple(p), 6, (0, 0, 255), -1)
cv2.polylines(vis, [pts_src.astype(int)], True, (0, 255, 0), 2)
cv2.imshow('Original with selected points', vis)
cv2.imshow('Perspective Rectified', warped)
cv2.waitKey(0)
cv2.destroyAllWindows()
