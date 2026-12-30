import cv2
import os

# Q5: Convert a colour image into grayscale and display both versions.
img = cv2.imread('astronaut.jpg')
if img is None:
    raise FileNotFoundError('Input image not found: astronaut.jpg')

gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
print(f'Colour image shape    : {img.shape} (H, W, Channels)')
print(f'Grayscale image shape : {gray.shape} (H, W)')

os.makedirs('output', exist_ok=True)
cv2.imwrite('output/astronaut_gray.jpg', gray)
print('Saved: output/astronaut_gray.jpg')

cv2.imshow('Original Colour Image', img)
cv2.imshow('Grayscale Image', gray)
cv2.waitKey(0)
cv2.destroyAllWindows()
