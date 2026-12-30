import cv2
import os

# Q39: Apply Sobel filters separately in the x and y directions and display both gradient images.
img = cv2.imread('cat.jpg', cv2.IMREAD_GRAYSCALE)
if img is None:
    raise FileNotFoundError('Input image not found: cat.jpg')

sobelx = cv2.Sobel(img, cv2.CV_64F, 1, 0, ksize=3)
sobely = cv2.Sobel(img, cv2.CV_64F, 0, 1, ksize=3)
sobelx_abs = cv2.convertScaleAbs(sobelx)
sobely_abs = cv2.convertScaleAbs(sobely)

print(f'Image size: {img.shape[1]}x{img.shape[0]}')
print('Sobel X: detects vertical edges (intensity changes along x).')
print('Sobel Y: detects horizontal edges (intensity changes along y).')

os.makedirs('output', exist_ok=True)
cv2.imwrite('output/sobel_x.jpg', sobelx_abs)
cv2.imwrite('output/sobel_y.jpg', sobely_abs)

cv2.imshow('Original', img)
cv2.imshow('Sobel X', sobelx_abs)
cv2.imshow('Sobel Y', sobely_abs)
cv2.waitKey(0)
cv2.destroyAllWindows()
