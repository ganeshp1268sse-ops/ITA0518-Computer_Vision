import cv2
import numpy as np
import os

# Q24: Use colour thresholds to remove the background from an image and display the extracted foreground.
img = cv2.imread('astronaut.jpg')
if img is None:
    raise FileNotFoundError('Input image not found: astronaut.jpg')

hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
# Threshold range for background (tune as needed); here we keep non-dark/warm-ish foreground as example.
lower = np.array([0, 20, 20])
upper = np.array([35, 255, 255])
mask = cv2.inRange(hsv, lower, upper)
# refine
kernel = np.ones((5,5), np.uint8)
mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)

foreground = cv2.bitwise_and(img, img, mask=mask)
background_removed = np.where(mask[:, :, None] == 255, img, 255)  # white background

print(f'Image: {img.shape[1]}x{img.shape[0]}')
print(f'Foreground pixels kept: {int((mask>0).sum())}')

os.makedirs('output', exist_ok=True)
cv2.imwrite('output/mask.png', mask)
cv2.imwrite('output/foreground.png', foreground)
cv2.imwrite('output/white_bg.png', background_removed)
print('Saved outputs to output/')

cv2.imshow('Original', img)
cv2.imshow('Mask', mask)
cv2.imshow('Foreground (background removed)', foreground)
cv2.waitKey(0)
cv2.destroyAllWindows()
