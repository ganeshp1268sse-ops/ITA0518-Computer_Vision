import cv2
import os

# Q46: Apply Gaussian smoothing before Canny edge detection and compare the result with edge detection without smoothing.
img = cv2.imread('cat.jpg', cv2.IMREAD_GRAYSCALE)
if img is None:
    raise FileNotFoundError('Input image not found: cat.jpg')

# Without smoothing
edges_no_blur = cv2.Canny(img, 50, 150)

# With smoothing
blurred = cv2.GaussianBlur(img, (5, 5), 1.4)
edges_blur = cv2.Canny(blurred, 50, 150)

print(f'Edge pixels without smoothing: {int((edges_no_blur>0).sum())}')
print(f'Edge pixels with smoothing   : {int((edges_blur>0).sum())}')
print('Observation: Smoothing reduces noise-induced false edges, giving cleaner contours.')

os.makedirs('output', exist_ok=True)
cv2.imwrite('output/canny_no_blur.png', edges_no_blur)
cv2.imwrite('output/canny_with_blur.png', edges_blur)

cv2.imshow('Canny without smoothing', edges_no_blur)
cv2.imshow('Canny with Gaussian smoothing', edges_blur)
cv2.waitKey(0)
cv2.destroyAllWindows()
