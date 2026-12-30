import cv2
import numpy as np
import matplotlib.pyplot as plt
import os

# Q6: Separate a colour image into red, green and blue channels and plot the histogram of each channel.
img = cv2.imread('astronaut.jpg')
if img is None:
    raise FileNotFoundError('Input image not found: astronaut.jpg')

b, g, r = cv2.split(img)
print(f'Image size : {img.shape[1]} x {img.shape[0]} (W x H)')
print(f'Channels   : B={b.shape}, G={g.shape}, R={r.shape}')

zeros = np.zeros_like(b)
blue_img = cv2.merge([b, zeros, zeros])
green_img = cv2.merge([zeros, g, zeros])
red_img = cv2.merge([zeros, zeros, r])

os.makedirs('output', exist_ok=True)
cv2.imwrite('output/blue_channel.jpg', blue_img)
cv2.imwrite('output/green_channel.jpg', green_img)
cv2.imwrite('output/red_channel.jpg', red_img)

plt.figure(figsize=(10, 5))
for ch, color, label in [(b, 'b', 'Blue'), (g, 'g', 'Green'), (r, 'r', 'Red')]:
    hist = cv2.calcHist([ch], [0], None, [256], [0, 256])
    plt.plot(hist, color=color, label=label)
plt.xlim([0, 256])
plt.title('Histogram of Blue, Green and Red Channels')
plt.xlabel('Pixel intensity')
plt.ylabel('Number of pixels')
plt.legend()
plt.tight_layout()
plt.savefig('output/rgb_histogram.png', dpi=150)
print('Saved outputs to output/ folder')

cv2.imshow('Original Image', img)
cv2.imshow('Blue Channel', blue_img)
cv2.imshow('Green Channel', green_img)
cv2.imshow('Red Channel', red_img)
plt.show()
cv2.waitKey(0)
cv2.destroyAllWindows()
