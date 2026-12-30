import cv2
import os

# Q16: Create a Python application that performs image rotation, resizing and grayscale conversion on a supplied image.
img = cv2.imread('cat.jpg')
if img is None:
    raise FileNotFoundError('Input image not found: cat.jpg')

print(f'Original: {img.shape[1]}x{img.shape[0]}')

# 1. Rotation
rotated = cv2.rotate(img, cv2.ROTATE_90_CLOCKWISE)
print(f'Rotated 90 deg: {rotated.shape[1]}x{rotated.shape[0]}')

# 2. Resizing (scale to 50%)
h, w = img.shape[:2]
resized = cv2.resize(img, (w // 2, h // 2), interpolation=cv2.INTER_AREA)
print(f'Resized 50%: {resized.shape[1]}x{resized.shape[0]}')

# 3. Grayscale conversion
gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
print(f'Grayscale: {gray.shape[1]}x{gray.shape[0]}, channels=1')

os.makedirs('output', exist_ok=True)
cv2.imwrite('output/rotated_90.jpg', rotated)
cv2.imwrite('output/resized_50.jpg', resized)
cv2.imwrite('output/grayscale.jpg', gray)
print('Saved outputs to output/ (rotated_90.jpg, resized_50.jpg, grayscale.jpg)')

cv2.imshow('Original', img)
cv2.imshow('Rotated 90 deg', rotated)
cv2.imshow('Resized 50%', resized)
cv2.imshow('Grayscale', gray)
cv2.waitKey(0)
cv2.destroyAllWindows()
