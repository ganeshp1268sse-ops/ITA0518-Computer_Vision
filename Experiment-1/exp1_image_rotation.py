import cv2

# Step 1: Read the input image
img = cv2.imread('cat.jpg')
if img is None:
    raise FileNotFoundError('Input image not found')
h, w = img.shape[:2]
print(f'Original image size   : {w} x {h} (W x H)')

# Step 2: Rotate clockwise through 90, 180 and 270 degrees
rot_90  = cv2.rotate(img, cv2.ROTATE_90_CLOCKWISE)
rot_180 = cv2.rotate(img, cv2.ROTATE_180)
rot_270 = cv2.rotate(img, cv2.ROTATE_90_COUNTERCLOCKWISE)  # 270 deg clockwise

# Step 3: Compare dimensions of the rotated outputs
for name, out in [('90', rot_90), ('180', rot_180), ('270', rot_270)]:
    oh, ow = out.shape[:2]
    print(f'Rotated {name:>3} deg size : {ow} x {oh} (W x H)')

# Step 4: Display all images in separate windows
cv2.imshow('Original Image', img)
cv2.imshow('Rotated 90 deg Clockwise', rot_90)
cv2.imshow('Rotated 180 deg Clockwise', rot_180)
cv2.imshow('Rotated 270 deg Clockwise', rot_270)
cv2.waitKey(0)
cv2.destroyAllWindows()
