import cv2
import numpy as np
import os

# Q31: Apply Gaussian smoothing with different kernel sizes and compare noise reduction and edge softness.
img = cv2.imread('cat.jpg', cv2.IMREAD_GRAYSCALE)
if img is None:
    raise FileNotFoundError('Input image not found: cat.jpg')

noise = np.random.normal(0, 20, img.shape).astype(np.float32)
noisy = np.clip(img.astype(np.float32) + noise, 0, 255).astype(np.uint8)

kernels = [(3,3), (7,7), (15,15)]
results = {}
for k in kernels:
    blurred = cv2.GaussianBlur(noisy, k, 0)
    lap_var = cv2.Laplacian(blurred, cv2.CV_64F).var()  # lower => softer edges
    results[k] = (blurred, lap_var)
    print(f'Kernel {k[0]}x{k[1]}: mean={blurred.mean():.2f}, std={blurred.std():.2f}, laplacian_var(sharpness)={lap_var:.2f}')

print('Observation: Larger kernels reduce noise more but soften edges (lower Laplacian variance).')

os.makedirs('output', exist_ok=True)
cv2.imwrite('output/noisy.jpg', noisy)
for k,(blurred,_) in results.items():
    cv2.imwrite(f'output/gaussian_{k[0]}x{k[1]}.jpg', blurred)

cv2.imshow('Noisy', noisy)
for k,(blurred,_) in results.items():
    cv2.imshow(f'Gaussian {k[0]}x{k[1]}', blurred)
cv2.waitKey(0)
cv2.destroyAllWindows()
