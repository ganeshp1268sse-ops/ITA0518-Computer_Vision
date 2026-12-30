import cv2
import os

# Q7: Resize an image to half and twice its original dimensions. Compare the visual quality of the outputs.
img = cv2.imread('cat.jpg')
if img is None:
    raise FileNotFoundError('Input image not found: cat.jpg')

h, w = img.shape[:2]
print(f'Original size : {w} x {h} (W x H)')

half = cv2.resize(img, (w // 2, h // 2), interpolation=cv2.INTER_AREA)
double = cv2.resize(img, (w * 2, h * 2), interpolation=cv2.INTER_CUBIC)

print(f'Half size     : {half.shape[1]} x {half.shape[0]} (W x H)')
print(f'Double size   : {double.shape[1]} x {double.shape[0]} (W x H)')
print('Observation: Half-size uses INTER_AREA (good for downscaling); double-size uses INTER_CUBIC (smoother upscaling).')

os.makedirs('output', exist_ok=True)
cv2.imwrite('output/half.jpg', half)
cv2.imwrite('output/double.jpg', double)
print('Saved: output/half.jpg, output/double.jpg')

cv2.imshow('Original', img)
cv2.imshow('Half Size (0.5x)', half)
cv2.imshow('Double Size (2x)', double)
cv2.waitKey(0)
cv2.destroyAllWindows()
