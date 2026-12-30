import cv2
import numpy as np
import os

# Q73: Create a function that draws corner rectangles whose sizes are proportional to the canvas dimensions.

def draw_corner_rectangles(width=800, height=600, frac=0.2, colors=None):
    canvas = np.ones((height, width, 3), dtype=np.uint8) * 255
    rw, rh = int(width * frac), int(height * frac)
    if colors is None:
        colors = [(255,0,0), (0,255,0), (0,0,255), (0,255,255)]
    corners = [(0,0), (width-rw,0), (0,height-rh), (width-rw,height-rh)]
    labels = ['Top-Left','Top-Right','Bottom-Left','Bottom-Right']
    for (x,y), color, label in zip(corners, colors, labels):
        cv2.rectangle(canvas, (x,y), (x+rw, y+rh), color, -1)
        print(f'{label}: pos=({x},{y}) size={rw}x{rh} color(BGR)={color}')
    return canvas

try:
    W = int(input('Canvas width  [800]: ') or '800')
    H = int(input('Canvas height [600]: ') or '600')
except ValueError:
    W,H = 800,600

canvas = draw_corner_rectangles(W, H, frac=0.2)
os.makedirs('output', exist_ok=True)
cv2.imwrite('output/corner_rectangles.png', canvas)
print('Saved: output/corner_rectangles.png')
cv2.imshow('Corner Rectangles (proportional)', canvas)
cv2.waitKey(0)
cv2.destroyAllWindows()
