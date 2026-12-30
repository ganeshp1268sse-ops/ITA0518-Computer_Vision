import cv2
import os

# Q34: Implement Canny edge detection on a grayscale image and display the detected edge map.
img = cv2.imread('cat.jpg', cv2.IMREAD_GRAYSCALE)
if img is None:
    raise FileNotFoundError('Input image not found: cat.jpg')

blur = cv2.GaussianBlur(img, (5, 5), 1.4)
edges = cv2.Canny(blur, 50, 150)

print(f'Image size: {img.shape[1]}x{img.shape[0]}')
print(f'Canny thresholds: low=50, high=150')
print(f'Edge pixels detected: {int((edges>0).sum())}')

os.makedirs('output', exist_ok=True)
cv2.imwrite('output/canny_edges.png', edges)
print('Saved: output/canny_edges.png')

cv2.imshow('Original Grayscale', img)
cv2.imshow('Canny Edge Map', edges)
cv2.waitKey(0)
cv2.destroyAllWindows()
