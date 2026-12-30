import cv2
import numpy as np
import os

# Q52: Develop an object-recognition program to locate a watch in an image and mark its position with a rectangle.
# This uses template matching. Provide 'watch_scene.jpg' (scene) and 'watch_template.jpg' (template).
# If template is missing, a self-demo is created by cropping a region from the scene.
scene_path = 'watch_scene.jpg'
template_path = 'watch_template.jpg'

scene = cv2.imread(scene_path)
if scene is None:
    # Self-contained demo: create a synthetic scene with a "watch-like" object
    scene = np.ones((400, 600, 3), dtype=np.uint8) * 200
    cv2.circle(scene, (300, 200), 60, (50, 50, 50), -1)
    cv2.circle(scene, (300, 200), 50, (220, 220, 220), -1)
    cv2.putText(scene, 'WATCH', (265, 210), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,0,0), 2)
    print('Demo scene created (no watch_scene.jpg found).')

template = cv2.imread(template_path)
if template is None:
    # crop a region as template for demo
    h, w = scene.shape[:2]
    template = scene[h//2-70:h//2+70, w//2-70:w//2+70].copy()
    print('Demo template created (no watch_template.jpg found).')

gray_scene = cv2.cvtColor(scene, cv2.COLOR_BGR2GRAY)
gray_tpl = cv2.cvtColor(template, cv2.COLOR_BGR2GRAY)
th, tw = gray_tpl.shape[:2]

res = cv2.matchTemplate(gray_scene, gray_tpl, cv2.TM_CCOEFF_NORMED)
min_val, max_val, min_loc, max_loc = cv2.minMaxLoc(res)
top_left = max_loc
bottom_right = (top_left[0] + tw, top_left[1] + th)

out = scene.copy()
cv2.rectangle(out, top_left, bottom_right, (0, 255, 0), 2)
cv2.putText(out, f'Match: {max_val:.2f}', (top_left[0], max(top_left[1]-10, 20)),
            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,255,0), 2)

print(f'Best match location: {top_left}, score: {max_val:.4f}')

os.makedirs('output', exist_ok=True)
cv2.imwrite('output/watch_detected.jpg', out)
print('Saved: output/watch_detected.jpg')

cv2.imshow('Template', template)
cv2.imshow('Detected Watch', out)
cv2.waitKey(0)
cv2.destroyAllWindows()
