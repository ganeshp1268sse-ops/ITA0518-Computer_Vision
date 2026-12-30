import cv2
import numpy as np
import os

# Q11: Display the grayscale image and its individual colour channel representations for comparison.
img = cv2.imread('astronaut.jpg')
if img is None:
    raise FileNotFoundError('Input image not found: astronaut.jpg')

gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
b, g, r = cv2.split(img)
zeros = np.zeros_like(b)

blue_vis = cv2.merge([b, zeros, zeros])
green_vis = cv2.merge([zeros, g, zeros])
red_vis = cv2.merge([zeros, zeros, r])
gray_bgr = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)

print(f'Original : {img.shape[1]}x{img.shape[0]}, channels={img.shape[2]}')
print(f'Grayscale: {gray.shape[1]}x{gray.shape[0]}, channels=1')

os.makedirs('output', exist_ok=True)
cv2.imwrite('output/gray.jpg', gray)
cv2.imwrite('output/blue_channel.jpg', blue_vis)
cv2.imwrite('output/green_channel.jpg', green_vis)
cv2.imwrite('output/red_channel.jpg', red_vis)

# Make a comparison montage (resize for display)
def label(im, text):
    out = im.copy()
    cv2.putText(out, text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
    return out

montage = np.hstack([label(gray_bgr,'GRAY'), label(blue_vis,'BLUE'), label(green_vis,'GREEN'), label(red_vis,'RED')])
cv2.imwrite('output/comparison.jpg', montage)
print('Saved outputs to output/')

cv2.imshow('Grayscale', gray)
cv2.imshow('Blue Channel', blue_vis)
cv2.imshow('Green Channel', green_vis)
cv2.imshow('Red Channel', red_vis)
cv2.imshow('Comparison (Gray|Blue|Green|Red)', montage)
cv2.waitKey(0)
cv2.destroyAllWindows()
