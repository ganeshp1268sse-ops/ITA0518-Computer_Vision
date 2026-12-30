import cv2
import numpy as np
import os

# Q19: Segment a foreground object using colour-based thresholding and display the binary mask.
img = cv2.imread('astronaut.jpg')
if img is None:
    raise FileNotFoundError('Input image not found: astronaut.jpg')

hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)

# Example threshold range (tuned for warm/orange tones; adjust as needed)
lower = np.array([5, 40, 40])
upper = np.array([25, 255, 255])
mask = cv2.inRange(hsv, lower, upper)

# Clean mask a bit
kernel = np.ones((5, 5), np.uint8)
mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)

foreground = cv2.bitwise_and(img, img, mask=mask)

print(f'Image size: {img.shape[1]}x{img.shape[0]}')
print(f'Foreground pixels: {int((mask > 0).sum())} / {mask.size}')
print(f'Threshold (HSV lower/upper): {lower.tolist()} / {upper.tolist()}')

os.makedirs('output', exist_ok=True)
cv2.imwrite('output/mask.png', mask)
cv2.imwrite('output/foreground.jpg', foreground)
print('Saved: output/mask.png, output/foreground.jpg')

cv2.imshow('Original', img)
cv2.imshow('Binary Mask', mask)
cv2.imshow('Segmented Foreground', foreground)
cv2.waitKey(0)
cv2.destroyAllWindows()
