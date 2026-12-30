import cv2
import numpy as np
import os

# Q59: Detect a watch in an image and assess the result by checking its bounding-box position and false detections.
scene_path = 'watch_scene.jpg'
template_path = 'watch_template.jpg'

scene = cv2.imread(scene_path)
if scene is None:
    scene = np.ones((400, 600, 3), dtype=np.uint8) * 200
    cv2.circle(scene, (300, 200), 60, (50,50,50), -1)
    cv2.circle(scene, (300, 200), 50, (220,220,220), -1)
    cv2.putText(scene, 'WATCH', (265,210), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,0,0), 2)
    print('Demo scene created.')
template = cv2.imread(template_path)
if template is None:
    h, w = scene.shape[:2]
    template = scene[h//2-70:h//2+70, w//2-70:w//2+70].copy()
    print('Demo template created.')

gray_scene = cv2.cvtColor(scene, cv2.COLOR_BGR2GRAY)
gray_tpl = cv2.cvtColor(template, cv2.COLOR_BGR2GRAY)
th, tw = gray_tpl.shape[:2]
res = cv2.matchTemplate(gray_scene, gray_tpl, cv2.TM_CCOEFF_NORMED)
min_val, max_val, min_loc, max_loc = cv2.minMaxLoc(res)

# Assess detections above a threshold (to see false positives too)
threshold = 0.8
locs = np.where(res >= threshold)
boxes = list(zip(*locs[::-1]))
# simple non-duplicate filter
filtered = []
for pt in boxes:
    if all(abs(pt[0]-p[0]) > tw//2 or abs(pt[1]-p[1]) > th//2 for p in filtered):
        filtered.append(pt)

out = scene.copy()
for i, pt in enumerate(filtered):
    cv2.rectangle(out, pt, (pt[0]+tw, pt[1]+th), (0,255,0), 2)
    cv2.putText(out, f'{i+1}', (pt[0], pt[1]-5), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,255,0), 2)

print(f'Best match: location={max_loc}, score={max_val:.4f}')
print(f'Detections above threshold {threshold}: {len(filtered)}')
print(f'Bounding box (best): top_left={max_loc}, bottom_right={(max_loc[0]+tw, max_loc[1]+th)}')
print('Assessment: 1 strong match expected at object location; extra boxes (if any) indicate false positives.')

os.makedirs('output', exist_ok=True)
cv2.imwrite('output/watch_assessed.jpg', out)
cv2.imshow('Watch detection assessment', out)
cv2.waitKey(0)
cv2.destroyAllWindows()
