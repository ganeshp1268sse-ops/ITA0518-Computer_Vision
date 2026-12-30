import cv2
import os

# Q67: Add a text watermark to an image using suitable font, size, colour and position settings.
img = cv2.imread('cat.jpg')
if img is None:
    raise FileNotFoundError('Input image not found: cat.jpg')

watermarked = img.copy()
text = 'Ganesh - CV Lab'
font = cv2.FONT_HERSHEY_SIMPLEX
scale = 1.0
color = (255, 255, 255)   # white
thickness = 2
position = (20, watermarked.shape[0] - 20)  # bottom-left

# add a subtle shadow for visibility
cv2.putText(watermarked, text, (position[0]+2, position[1]+2), font, scale, (0,0,0), thickness+1, cv2.LINE_AA)
cv2.putText(watermarked, text, position, font, scale, color, thickness, cv2.LINE_AA)

print(f'Watermark text: {text}')
print(f'Font scale: {scale}, thickness: {thickness}, color(BGR): {color}, position: {position}')

os.makedirs('output', exist_ok=True)
cv2.imwrite('output/watermarked.jpg', watermarked)
print('Saved: output/watermarked.jpg')

cv2.imshow('Original', img)
cv2.imshow('Watermarked', watermarked)
cv2.waitKey(0)
cv2.destroyAllWindows()
