import cv2
import numpy as np
import os

# Q48: Test an edge or corner detection method on images with different noise levels and document the observed outputs.
img = cv2.imread('cat.jpg', cv2.IMREAD_GRAYSCALE)
if img is None:
    raise FileNotFoundError('Input image not found: cat.jpg')

os.makedirs('output', exist_ok=True)
noise_levels = [0, 10, 30, 60]
print('Noise sigma | Canny edge pixels | Harris corner pixels')
print('-' * 55)
for sigma in noise_levels:
    if sigma == 0:
        noisy = img.copy()
    else:
        noise = np.random.normal(0, sigma, img.shape).astype(np.float32)
        noisy = np.clip(img.astype(np.float32) + noise, 0, 255).astype(np.uint8)

    edges = cv2.Canny(noisy, 50, 150)
    gray_f = np.float32(noisy)
    dst = cv2.cornerHarris(gray_f, 2, 3, 0.04)
    dst = cv2.dilate(dst, None)
    corners = int((dst > 0.01 * dst.max()).sum())
    edge_count = int((edges > 0).sum())
    print(f'{sigma:11d} | {edge_count:17d} | {corners}')

    cv2.imwrite(f'output/noise_{sigma}_input.jpg', noisy)
    cv2.imwrite(f'output/noise_{sigma}_canny.png', edges)

print('Observation: Higher noise increases false edge/corner detections; pre-smoothing helps.')
cv2.imshow('Original', img)
cv2.waitKey(0)
cv2.destroyAllWindows()
