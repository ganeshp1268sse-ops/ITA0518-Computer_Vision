import cv2
import os

# Q21: Threshold-based image segmentation that allows the user to specify the threshold value.
img = cv2.imread('cat.jpg', cv2.IMREAD_GRAYSCALE)
if img is None:
    raise FileNotFoundError('Input image not found: cat.jpg')

try:
    t = int(input('Enter threshold value (0-255) [default 127]: ') or '127')
except ValueError:
    t = 127
t = max(0, min(255, t))

_, binary = cv2.threshold(img, t, 255, cv2.THRESH_BINARY)
_, binary_inv = cv2.threshold(img, t, 255, cv2.THRESH_BINARY_INV)

print(f'Threshold used: {t}')
print(f'Foreground pixels (binary): {int((binary > 0).sum())}')
print(f'Foreground pixels (binary_inv): {int((binary_inv > 0).sum())}')

os.makedirs('output', exist_ok=True)
cv2.imwrite('output/binary.png', binary)
cv2.imwrite('output/binary_inv.png', binary_inv)
print('Saved: output/binary.png, output/binary_inv.png')

cv2.imshow('Original Grayscale', img)
cv2.imshow(f'Binary (t={t})', binary)
cv2.imshow(f'Binary Inverted (t={t})', binary_inv)
cv2.waitKey(0)
cv2.destroyAllWindows()
