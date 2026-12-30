import cv2
import numpy as np
import os

# Q43: Select four points from a skewed document image and use perspective transformation to rectify it.
# A synthetic skewed "document" is created so the demo is self-contained.
img = np.ones((500, 700, 3), dtype=np.uint8) * 255
cv2.putText(img, 'DOCUMENT TITLE', (150, 100), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0,0,0), 2)
for i, line in enumerate(['This is a sample document.', 'Perspective transform rectifies', 'a skewed view to a top-down view.', 'Four points define the mapping.']):
    cv2.putText(img, line, (80, 180 + i*60), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (30,30,30), 2)
cv2.rectangle(img, (40,40), (660,460), (0,0,0), 2)

h, w = img.shape[:2]
# Simulate skew by perspective-warping the document to a quadrilateral
src = np.float32([[0,0],[w,0],[w,h],[0,h]])
skewed_pts = np.float32([[80,60],[620,20],[700,450],[20,480]])
M_skew = cv2.getPerspectiveTransform(src, skewed_pts)
skewed = cv2.warpPerspective(img, M_skew, (w, 500), borderValue=(200,200,200))

# Now rectify: select 4 points from skewed and map to rectangle
pts_src = skewed_pts
pts_dst = np.float32([[0,0],[w,0],[w,h],[0,h]])
M = cv2.getPerspectiveTransform(pts_src, pts_dst)
rectified = cv2.warpPerspective(skewed, M, (w, h))

print('Selected skewed points:\n', pts_src)
print('Destination rectangle:\n', pts_dst)

os.makedirs('output', exist_ok=True)
cv2.imwrite('output/skewed_document.jpg', skewed)
cv2.imwrite('output/rectified_document.jpg', rectified)

cv2.imshow('Skewed Document', skewed)
cv2.imshow('Rectified Document', rectified)
cv2.waitKey(0)
cv2.destroyAllWindows()
