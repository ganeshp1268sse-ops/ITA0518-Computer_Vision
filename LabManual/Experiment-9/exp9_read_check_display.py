import cv2
import os
import sys

# Q9: Read an image, check whether it has loaded successfully, and display its width, height and number of channels.
path = 'cat.jpg'
img = cv2.imread(path)

if img is None:
    print(f'Error: image "{path}" could not be loaded. Check the path and file format.')
    sys.exit(1)

print(f'Image loaded successfully: {path}')
h, w = img.shape[:2]
channels = img.shape[2] if len(img.shape) == 3 else 1
print(f'Width    : {w} pixels')
print(f'Height   : {h} pixels')
print(f'Channels : {channels}')

cv2.imshow('Loaded Image', img)
cv2.waitKey(0)
cv2.destroyAllWindows()
