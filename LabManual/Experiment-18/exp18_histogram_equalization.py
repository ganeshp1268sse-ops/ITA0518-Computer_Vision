import cv2
import matplotlib.pyplot as plt
import os

# Q18: Implement histogram equalization on a low-contrast grayscale image. Display original and enhanced histograms.
img = cv2.imread('cat.jpg')
if img is None:
    raise FileNotFoundError('Input image not found: cat.jpg')

gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

# Simulate low contrast by compressing the intensity range
low_contrast = cv2.convertScaleAbs(gray, alpha=0.5, beta=60)
equalized = cv2.equalizeHist(low_contrast)

print(f'Low-contrast  - min: {low_contrast.min()}, max: {low_contrast.max()}, mean: {low_contrast.mean():.2f}')
print(f'Equalized     - min: {equalized.min()}, max: {equalized.max()}, mean: {equalized.mean():.2f}')

os.makedirs('output', exist_ok=True)
cv2.imwrite('output/low_contrast.jpg', low_contrast)
cv2.imwrite('output/equalized.jpg', equalized)

plt.figure(figsize=(10, 4))
plt.subplot(1, 2, 1)
plt.hist(low_contrast.ravel(), 256, [0, 256], color='gray')
plt.title('Low-Contrast Histogram')
plt.xlabel('Intensity'); plt.ylabel('Frequency')
plt.subplot(1, 2, 2)
plt.hist(equalized.ravel(), 256, [0, 256], color='black')
plt.title('Equalized Histogram')
plt.xlabel('Intensity'); plt.ylabel('Frequency')
plt.tight_layout()
plt.savefig('output/histograms.png', dpi=150)
print('Saved outputs to output/')

cv2.imshow('Low-Contrast Grayscale', low_contrast)
cv2.imshow('Histogram Equalized', equalized)
plt.show()
cv2.waitKey(0)
cv2.destroyAllWindows()
