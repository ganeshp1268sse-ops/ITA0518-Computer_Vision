import cv2
import os

# Q74: Add a watermark to an image, display the result and save it without overwriting the original file.
src_path = 'cat.jpg'
img = cv2.imread(src_path)
if img is None:
    raise FileNotFoundError(f'Input image not found: {src_path}')

watermarked = img.copy()
text = 'Ganesh - CV Lab'
font = cv2.FONT_HERSHEY_SIMPLEX
pos = (20, watermarked.shape[0] - 20)
cv2.putText(watermarked, text, (pos[0]+2,pos[1]+2), font, 1.0, (0,0,0), 3, cv2.LINE_AA)
cv2.putText(watermarked, text, pos, font, 1.0, (255,255,255), 2, cv2.LINE_AA)

os.makedirs('output', exist_ok=True)
out_path = 'output/cat_watermarked.jpg'
# ensure we don't overwrite original
if os.path.abspath(out_path) == os.path.abspath(src_path):
    raise RuntimeError('Refusing to overwrite original image.')
cv2.imwrite(out_path, watermarked)

print(f'Original file: {src_path} (unchanged)')
print(f'Watermarked saved as: {out_path}')
print(f'Original exists: {os.path.exists(src_path)}')
print(f'Output exists: {os.path.exists(out_path)}')

cv2.imshow('Original', img)
cv2.imshow('Watermarked', watermarked)
cv2.waitKey(0)
cv2.destroyAllWindows()
