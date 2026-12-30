import cv2
import numpy as np
import os

# Q41: Modify the Harris corner detector parameters and observe how the threshold changes the detected corners.
img = cv2.imread('chessboard.png')
if img is None:
    img = cv2.imread('cat.jpg')
if img is None:
    raise FileNotFoundError('Input image not found (chessboard.png or cat.jpg)')

gray = np.float32(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY))
dst = cv2.cornerHarris(gray, blockSize=2, ksize=3, k=0.04)
dst = cv2.dilate(dst, None)

os.makedirs('output', exist_ok=True)
for frac, name in [(0.01, 'low'), (0.05, 'medium'), (0.1, 'high')]:
    out = img.copy()
    thresh = frac * dst.max()
    out[dst > thresh] = [0, 0, 255]
    count = int((dst > thresh).sum())
    print(f'Threshold fraction={frac:.2f} (value={thresh:.6f}) -> corner pixels marked: {count}')
    cv2.imwrite(f'output/harris_{name}.jpg', out)
    cv2.imshow(f'Harris threshold {name} ({frac})', out)

print('Observation: Lower threshold detects more (including weaker) corners; higher threshold keeps only strongest corners.')
cv2.waitKey(0)
cv2.destroyAllWindows()
