import cv2
import os

# Q28: Implement global thresholding and Otsu thresholding on the same grayscale image and compare the results.
img = cv2.imread('cat.jpg', cv2.IMREAD_GRAYSCALE)
if img is None:
    raise FileNotFoundError('Input image not found: cat.jpg')

# Global threshold
t_global = 127
ret_g, global_th = cv2.threshold(img, t_global, 255, cv2.THRESH_BINARY)
# Otsu threshold
ret_o, otsu_th = cv2.threshold(img, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

print(f'Global threshold value: {t_global}')
print(f'Otsu computed threshold: {ret_o}')
print(f'Global white pixels: {int((global_th>0).sum())}')
print(f'Otsu white pixels  : {int((otsu_th>0).sum())}')
print('Observation: Otsu automatically selects a threshold that minimizes intra-class variance.')

os.makedirs('output', exist_ok=True)
cv2.imwrite('output/global_threshold.png', global_th)
cv2.imwrite('output/otsu_threshold.png', otsu_th)

cv2.imshow('Original Grayscale', img)
cv2.imshow(f'Global Threshold (t={t_global})', global_th)
cv2.imshow(f'Otsu Threshold (t={ret_o:.1f})', otsu_th)
cv2.waitKey(0)
cv2.destroyAllWindows()
