import cv2
import numpy as np
import os

# Q26: Apply morphological opening to remove small foreground noise from a binary image.
img = cv2.imread('cat.jpg', cv2.IMREAD_GRAYSCALE)
if img is None:
    raise FileNotFoundError('Input image not found: cat.jpg')

_, binary = cv2.threshold(img, 127, 255, cv2.THRESH_BINARY)
# add salt noise
noisy = binary.copy()
rng = np.random.default_rng(42)
noise = rng.random(binary.shape)
noisy[noise < 0.01] = 255

kernel = np.ones((3, 3), np.uint8)
opened = cv2.morphologyEx(noisy, cv2.MORPH_OPEN, kernel)

print(f'White pixels (noisy) : {int((noisy>0).sum())}')
print(f'White pixels (opened): {int((opened>0).sum())}')
print('Observation: Opening (erosion then dilation) removes small foreground noise specks.')

os.makedirs('output', exist_ok=True)
cv2.imwrite('output/noisy_binary.png', noisy)
cv2.imwrite('output/opened.png', opened)
cv2.imshow('Noisy Binary', noisy)
cv2.imshow('After Opening', opened)
cv2.waitKey(0)
cv2.destroyAllWindows()
