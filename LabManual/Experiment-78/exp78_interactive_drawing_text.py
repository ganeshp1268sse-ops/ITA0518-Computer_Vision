import cv2
import numpy as np
import os

# Q78: Develop an interactive drawing program that accepts text input and displays it with geometric shapes.
canvas = np.ones((500, 800, 3), dtype=np.uint8) * 255

try:
    text = input('Enter text to display [default: Hello CV Lab]: ') or 'Hello CV Lab'
except EOFError:
    text = 'Hello CV Lab'

# Draw geometric shapes
cv2.rectangle(canvas, (30, 30), (770, 470), (0, 0, 0), 2)
cv2.circle(canvas, (120, 150), 70, (255, 180, 0), 3)
cv2.rectangle(canvas, (250, 90), (450, 220), (0, 180, 0), 3)
cv2.line(canvas, (500, 220), (740, 90), (0, 0, 255), 3)
cv2.ellipse(canvas, (620, 160), (90, 50), 0, 0, 360, (180, 0, 180), 2)

# Place user text
cv2.putText(canvas, text, (80, 350), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (50, 50, 200), 2, cv2.LINE_AA)
cv2.putText(canvas, 'Shapes + User Text', (80, 420), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (100,100,100), 1, cv2.LINE_AA)

print(f'Text displayed: {text}')

os.makedirs('output', exist_ok=True)
cv2.imwrite('output/interactive_drawing.png', canvas)
print('Saved: output/interactive_drawing.png')

cv2.imshow('Interactive Drawing', canvas)
cv2.waitKey(0)
cv2.destroyAllWindows()
