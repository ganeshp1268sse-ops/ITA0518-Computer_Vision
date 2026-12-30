import cv2
import os

# Q15: Convert an image to grayscale, save the output and verify that the file was created.
img = cv2.imread('cat.jpg')
if img is None:
    raise FileNotFoundError('Input image not found: cat.jpg')

gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
print(f'Original shape : {img.shape}')
print(f'Grayscale shape: {gray.shape}')

os.makedirs('output', exist_ok=True)
out_path = os.path.abspath('output/cat_gray.jpg')
ok = cv2.imwrite(out_path, gray)
print(f'cv2.imwrite returned: {ok}')
exists = os.path.exists(out_path)
size = os.path.getsize(out_path) if exists else 0
print(f'File exists: {exists}')
print(f'File size  : {size} bytes')
print(f'Verification: {"PASS - file created" if exists and size > 0 else "FAIL"}')

cv2.imshow('Original', img)
cv2.imshow('Grayscale', gray)
cv2.waitKey(0)
cv2.destroyAllWindows()
