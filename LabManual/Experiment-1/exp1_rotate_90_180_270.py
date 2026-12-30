import cv2

# Q1: Rotate an input image by 90, 180 and 270 degrees. Display and save each result.
img = cv2.imread('cat.jpg')
if img is None:
    raise FileNotFoundError('Input image not found: cat.jpg')

h, w = img.shape[:2]
print(f'Original image size   : {w} x {h} (W x H)')

rot_90 = cv2.rotate(img, cv2.ROTATE_90_CLOCKWISE)
rot_180 = cv2.rotate(img, cv2.ROTATE_180)
rot_270 = cv2.rotate(img, cv2.ROTATE_90_COUNTERCLOCKWISE)  # 270 deg clockwise

for name, out in [('90', rot_90), ('180', rot_180), ('270', rot_270)]:
    oh, ow = out.shape[:2]
    print(f'Rotated {name:>3} deg size : {ow} x {oh} (W x H)')

cv2.imwrite('output_rot_90.jpg', rot_90)
cv2.imwrite('output_rot_180.jpg', rot_180)
cv2.imwrite('output_rot_270.jpg', rot_270)
print('Saved: output_rot_90.jpg, output_rot_180.jpg, output_rot_270.jpg')

cv2.imshow('Original Image', img)
cv2.imshow('Rotated 90 deg Clockwise', rot_90)
cv2.imshow('Rotated 180 deg Clockwise', rot_180)
cv2.imshow('Rotated 270 deg Clockwise', rot_270)
cv2.waitKey(0)
cv2.destroyAllWindows()
