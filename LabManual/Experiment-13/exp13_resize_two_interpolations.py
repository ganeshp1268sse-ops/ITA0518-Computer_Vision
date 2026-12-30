import cv2
import os

# Q13: Resize a supplied image using two interpolation methods and report the differences in sharpness and pixelation.
img = cv2.imread('cat.jpg')
if img is None:
    raise FileNotFoundError('Input image not found: cat.jpg')

h, w = img.shape[:2]
print(f'Original size: {w} x {h} (W x H)')

# Upscale by 4x to make differences obvious
scale = 4
new_size = (w * scale, h * scale)
nearest = cv2.resize(img, new_size, interpolation=cv2.INTER_NEAREST)
bicubic = cv2.resize(img, new_size, interpolation=cv2.INTER_CUBIC)

print(f'Nearest-neighbour resized: {nearest.shape[1]} x {nearest.shape[0]}')
print(f'Bicubic resized          : {bicubic.shape[1]} x {bicubic.shape[0]}')

# Simple sharpness metric: variance of Laplacian (higher = sharper edges)
gray_n = cv2.cvtColor(nearest, cv2.COLOR_BGR2GRAY)
gray_b = cv2.cvtColor(bicubic, cv2.COLOR_BGR2GRAY)
sharp_n = cv2.Laplacian(gray_n, cv2.CV_64F).var()
sharp_b = cv2.Laplacian(gray_b, cv2.CV_64F).var()
print(f'Sharpness (Laplacian variance) - Nearest: {sharp_n:.2f}')
print(f'Sharpness (Laplacian variance) - Bicubic: {sharp_b:.2f}')
print('Observation: Nearest-neighbour shows blocky/pixelated edges; Bicubic produces smoother gradients but can look slightly softer.')

os.makedirs('output', exist_ok=True)
cv2.imwrite('output/nearest_4x.jpg', nearest)
cv2.imwrite('output/bicubic_4x.jpg', bicubic)
print('Saved outputs to output/')

cv2.imshow('Original', img)
cv2.imshow('Nearest-neighbour (4x) - pixelated', nearest)
cv2.imshow('Bicubic (4x) - smoother', bicubic)
cv2.waitKey(0)
cv2.destroyAllWindows()
