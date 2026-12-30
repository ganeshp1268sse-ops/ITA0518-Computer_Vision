import cv2
import numpy as np
import os

# Q66: Create a white image of user-defined dimensions and draw four coloured rectangles at its corners.
try:
    W = int(input('Enter canvas width  [default 800]: ') or '800')
    H = int(input('Enter canvas height [default 600]: ') or '600')
except ValueError:
    W, H = 800, 600

canvas = np.ones((H, W, 3), dtype=np.uint8) * 255

# Rectangle size proportional to canvas
rw, rh = max(40, W // 6), max(30, H // 6)
colors = [(255, 0, 0), (0, 255, 0), (0, 0, 255), (0, 255, 255)]  # B,G,R,Yellow
corners = [
    (0, 0),
    (W - rw, 0),
    (0, H - rh),
    (W - rw, H - rh),
]
names = ['Top-Left (Blue)', 'Top-Right (Green)', 'Bottom-Left (Red)', 'Bottom-Right (Yellow)']

for (x, y), color, name in zip(corners, colors, names):
    cv2.rectangle(canvas, (x, y), (x + rw, y + rh), color, -1)
    print(f'{name}: ({x},{y}) to ({x+rw},{y+rh})')

os.makedirs('output', exist_ok=True)
cv2.imwrite('output/corner_rectangles.png', canvas)
print('Saved: output/corner_rectangles.png')

cv2.imshow('Corner Rectangles', canvas)
cv2.waitKey(0)
cv2.destroyAllWindows()
