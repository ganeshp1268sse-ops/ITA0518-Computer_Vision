import cv2
import numpy as np
import os

# Q17: Apply Gaussian smoothing to a noisy grayscale image and display the filtered result.
img = cv2.imread('cat.jpg')
if img is None:
    raise FileNotFoundError('Input image not found: cat.jpg')

gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

# Add synthetic Gaussian noise to demonstrate smoothing
noise = np.random.normal(0, 20, gray.shape).astype(np.float32)
noisy = np.clip(gray.astype(np.float32) + noise, 0, 255).astype(np.uint8)

# Apply Gaussian smoothing
blurred = cv2.GaussianBlur(noisy, (5, 5), 1.0)

print(f'Image size        : {gray.shape[1]}x{gray.shape[0]}')
print(f'Noisy image mean  : {noisy.mean():.2f}, std: {noisy.std():.2f}')
print(f'Blurred image mean: {blurred.mean():.2f}, std: {blurred.std():.2f}')
print('Observation: Gaussian smoothing reduces high-frequency noise, producing a smoother image.')

os.makedirs('output', exist_ok=True)
cv2.imwrite('output/noisy_gray.jpg', noisy)
cv2.imwrite('output/gaussian_smoothed.jpg', blurred)

cv2.imshow('Original Grayscale', gray)
cv2.imshow('Noisy Grayscale', noisy)
cv2.imshow('Gaussian Smoothed (5x5)', blurred)
cv2.waitKey(0)
cv2.destroyAllWindows()
