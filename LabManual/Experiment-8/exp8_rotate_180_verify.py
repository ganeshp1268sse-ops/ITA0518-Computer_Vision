import cv2
import os

# Q8: Rotate an image by 180 degrees clockwise and verify the output dimensions.
img = cv2.imread('cat.jpg')
if img is None:
    raise FileNotFoundError('Input image not found: cat.jpg')

h, w = img.shape[:2]
print(f'Original size : {w} x {h} (W x H)')

rot_180 = cv2.rotate(img, cv2.ROTATE_180)
rh, rw = rot_180.shape[:2]
print(f'Rotated 180   : {rw} x {rh} (W x H)')
print(f'Dimensions unchanged: { (w, h) == (rw, rh) }')

os.makedirs('output', exist_ok=True)
cv2.imwrite('output/rotated_180.jpg', rot_180)
print('Saved: output/rotated_180.jpg')

cv2.imshow('Original', img)
cv2.imshow('Rotated 180 deg Clockwise', rot_180)
cv2.waitKey(0)
cv2.destroyAllWindows()
