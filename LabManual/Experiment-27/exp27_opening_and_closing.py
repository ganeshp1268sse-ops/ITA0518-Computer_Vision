import cv2
import numpy as np
import os

# Q27: Apply both opening and closing operations and display their outputs separately.
img = cv2.imread('cat.jpg', cv2.IMREAD_GRAYSCALE)
if img is None:
    raise FileNotFoundError('Input image not found: cat.jpg')

_, binary = cv2.threshold(img, 127, 255, cv2.THRESH_BINARY)
kernel = np.ones((5, 5), np.uint8)

opened = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel)
closed = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel)

print(f'Original binary white pixels: {int((binary>0).sum())}')
print(f'Opened white pixels         : {int((opened>0).sum())}')
print(f'Closed white pixels         : {int((closed>0).sum())}')
print('Observation: Opening removes small bright noise; closing fills small dark holes.')

os.makedirs('output', exist_ok=True)
cv2.imwrite('output/opened.png', opened)
cv2.imwrite('output/closed.png', closed)

cv2.imshow('Binary', binary)
cv2.imshow('Opening', opened)
cv2.imshow('Closing', closed)
cv2.waitKey(0)
cv2.destroyAllWindows()
