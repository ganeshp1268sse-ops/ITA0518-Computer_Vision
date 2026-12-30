import cv2
import numpy as np
import os

# Q70: Draw a rectangle, a circle and user-defined text on a white canvas.
canvas = np.ones((500, 700, 3), dtype=np.uint8) * 255

# Rectangle
cv2.rectangle(canvas, (50, 50), (300, 200), (255, 0, 0), 3)
print('Drew rectangle: (50,50)-(300,200) color=Blue')

# Circle
cv2.circle(canvas, (500, 150), 80, (0, 200, 0), 3)
print('Drew circle: center=(500,150) radius=80 color=Green')

# User-defined text
try:
    text = input('Enter text to draw [default: Hello OpenCV]: ') or 'Hello OpenCV'
except EOFError:
    text = 'Hello OpenCV'
cv2.putText(canvas, text, (100, 380), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 0, 255), 2, cv2.LINE_AA)
print(f'Drew text: "{text}" at (100,380) color=Red')

os.makedirs('output', exist_ok=True)
cv2.imwrite('output/shapes_text.png', canvas)
print('Saved: output/shapes_text.png')

cv2.imshow('Shapes and Text', canvas)
cv2.waitKey(0)
cv2.destroyAllWindows()
