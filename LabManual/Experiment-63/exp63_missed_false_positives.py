import cv2
import os

# Q63: Create a test program to identify missed detections and false positives in face or object detection output.
# Approach: run detector, save annotated output, and log detections for manual review against ground truth.
img_path = 'people.jpg'
img = cv2.imread(img_path)
if img is None:
    raise FileNotFoundError(f'Input image not found: {img_path}')

gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
faces = face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(30,30))

print(f'Detections: {len(faces)}')
for i,(x,y,w,h) in enumerate(faces, 1):
    cv2.rectangle(img,(x,y),(x+w,y+h),(0,255,0),2)
    cv2.putText(img, str(i), (x, y-5), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,255,0), 2)
    print(f'  #{i} bbox=(x={x}, y={y}, w={w}, h={h})')

# Manual verification template
gt = None
try:
    gt = int(input('Enter ground-truth face count (or press Enter to skip): ') or '0')
except Exception:
    gt = 0
if gt > 0:
    tp = min(gt, len(faces))
    missed = max(0, gt - len(faces))
    false_pos = max(0, len(faces) - gt)
    print(f'Ground truth: {gt}')
    print(f'Approx true positives (by count): {tp}')
    print(f'Missed detections (approx): {missed}')
    print(f'False positives (approx): {false_pos}')
else:
    print('No ground truth provided; inspect output image to mark missed/false positives manually.')

os.makedirs('output', exist_ok=True)
cv2.imwrite('output/detections_review.jpg', img)
print('Saved: output/detections_review.jpg')
cv2.imshow('Review detections', img)
cv2.waitKey(0)
cv2.destroyAllWindows()
