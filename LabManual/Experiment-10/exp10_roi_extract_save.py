import cv2
import os

# Q10: Implement ROI extraction in OpenCV and save the selected region as a separate image file.
img = cv2.imread('astronaut.jpg')
if img is None:
    raise FileNotFoundError('Input image not found: astronaut.jpg')

# Define ROI (row range, col range)
y1, y2, x1, x2 = 30, 170, 170, 290
roi = img[y1:y2, x1:x2].copy()
rh, rw = roi.shape[:2]
print(f'Original size : {img.shape[1]} x {img.shape[0]} (W x H)')
print(f'ROI (x1={x1},y1={y1},x2={x2},y2={y2}) size : {rw} x {rh} (W x H)')

os.makedirs('output', exist_ok=True)
out_path = 'output/roi_extracted.jpg'
cv2.imwrite(out_path, roi)
print(f'Saved ROI to: {out_path}')

cv2.imshow('Original Image', img)
cv2.imshow('Extracted ROI', roi)
cv2.waitKey(0)
cv2.destroyAllWindows()
