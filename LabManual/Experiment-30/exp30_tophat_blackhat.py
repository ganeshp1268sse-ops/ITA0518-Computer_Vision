import cv2
import numpy as np
import os

# Q30: Implement top-hat and black-hat transformations and compare the bright and dark details highlighted.
img = cv2.imread('cat.jpg', cv2.IMREAD_GRAYSCALE)
if img is None:
    raise FileNotFoundError('Input image not found: cat.jpg')

kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (15, 15))
tophat = cv2.morphologyEx(img, cv2.MORPH_TOPHAT, kernel)
blackhat = cv2.morphologyEx(img, cv2.MORPH_BLACKHAT, kernel)

print(f'Kernel: 15x15 rectangular')
print(f'Top-hat    mean intensity: {tophat.mean():.2f} (highlights bright details)')
print(f'Black-hat  mean intensity: {blackhat.mean():.2f} (highlights dark details)')

os.makedirs('output', exist_ok=True)
cv2.imwrite('output/tophat.png', tophat)
cv2.imwrite('output/blackhat.png', blackhat)

cv2.imshow('Original Grayscale', img)
cv2.imshow('Top-hat (bright details)', tophat)
cv2.imshow('Black-hat (dark details)', blackhat)
cv2.waitKey(0)
cv2.destroyAllWindows()
