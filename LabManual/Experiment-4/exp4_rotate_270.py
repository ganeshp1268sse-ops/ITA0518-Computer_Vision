import cv2
import os

# Q4: Rotate an image exactly 270 degrees clockwise and save the rotated output.
img = cv2.imread('coffee.jpg')
if img is None:
    raise FileNotFoundError('Input image not found: coffee.jpg')

h, w = img.shape[:2]
print(f'Original image  : {w} x {h} (W x H)')

# 270 degrees clockwise == 90 degrees counter-clockwise
rot_270 = cv2.rotate(img, cv2.ROTATE_90_COUNTERCLOCKWISE)
rh, rw = rot_270.shape[:2]
print(f'Rotated 270 deg : {rw} x {rh} (W x H)')

os.makedirs('output', exist_ok=True)
out_path = os.path.join('output', 'coffee_rotated_270.jpg')
cv2.imwrite(out_path, rot_270)
print('Saved:', out_path)

cv2.imshow('Original Image', img)
cv2.imshow('Rotated 270 deg Clockwise', rot_270)
cv2.waitKey(0)
cv2.destroyAllWindows()
