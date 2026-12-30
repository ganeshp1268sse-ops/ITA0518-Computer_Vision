import cv2
import numpy as np
import os

# Q60: Compare face detection results for images containing single and multiple people.
# Uses provided images if available; otherwise creates a small report using people.jpg.
single_path = 'single.jpg'
multi_path = 'group.jpg'
fallback = 'people.jpg'

face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
if face_cascade.empty():
    raise RuntimeError('Failed to load face cascade.')

def detect(path, label):
    img = cv2.imread(path)
    if img is None:
        return None, 0
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray, 1.1, 5, minSize=(30,30))
    for (x,y,w,h) in faces:
        cv2.rectangle(img, (x,y),(x+w,y+h),(0,255,0),2)
    cv2.putText(img, f'{label}: {len(faces)} face(s)', (10,30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0,0,255), 2)
    return img, len(faces)

os.makedirs('output', exist_ok=True)
results = []
for label, path in [('Single', single_path), ('Multiple', multi_path)]:
    out, count = detect(path, label)
    if out is None:
        # fallback: try people.jpg for at least one demo
        out, count = detect(fallback, label + ' (fallback)')
        if out is None:
            print(f'{label}: no image found ({path} / {fallback})')
            continue
        path = fallback
    results.append((label, os.path.basename(path), count))
    cv2.imwrite(f'output/{label.lower()}_result.jpg', out)
    print(f'{label} image ({os.path.basename(path)}): {count} face(s) detected')

print('Comparison:')
for label, name, count in results:
    print(f'  {label}: {count} face(s)')
print('Observation: Detector can find multiple faces; accuracy may vary with scale, occlusion, and lighting.')
