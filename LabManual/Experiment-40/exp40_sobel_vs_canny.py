import cv2
import os

# Q40: Compare Sobel and Canny edge detection by applying both techniques to the same input image.
img = cv2.imread('cat.jpg', cv2.IMREAD_GRAYSCALE)
if img is None:
    raise FileNotFoundError('Input image not found: cat.jpg')

# Sobel (combined magnitude)
sobelx = cv2.Sobel(img, cv2.CV_64F, 1, 0, ksize=3)
sobely = cv2.Sobel(img, cv2.CV_64F, 0, 1, ksize=3)
sobel = cv2.convertScaleAbs(cv2.magnitude(sobelx, sobely))

# Canny
blur = cv2.GaussianBlur(img, (5,5), 1.0)
canny = cv2.Canny(blur, 50, 150)

print(f'Sobel edge pixels (non-zero): {int((sobel>0).sum())}')
print(f'Canny edge pixels (non-zero): {int((canny>0).sum())}')
print('Observation: Sobel gives gradient magnitude (thicker/softer edges); Canny gives thin, well-localized edges with hysteresis.')

os.makedirs('output', exist_ok=True)
cv2.imwrite('output/sobel.jpg', sobel)
cv2.imwrite('output/canny.png', canny)

cv2.imshow('Original', img)
cv2.imshow('Sobel (magnitude)', sobel)
cv2.imshow('Canny', canny)
cv2.waitKey(0)
cv2.destroyAllWindows()
