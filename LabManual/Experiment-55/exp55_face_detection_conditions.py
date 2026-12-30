import cv2
import os
import glob

# Q55: Test Haar Cascade face detection on images with different lighting conditions and face orientations.
# Place test images in the 'images/' folder (or use people.jpg as a single test).
image_paths = sorted(glob.glob('images/*.*'))
if not image_paths:
    image_paths = ['people.jpg']

face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
if face_cascade.empty():
    raise RuntimeError('Failed to load face cascade.')

os.makedirs('output', exist_ok=True)
print('Image | Faces detected')
print('-' * 40)
for path in image_paths:
    img = cv2.imread(path)
    if img is None:
        print(f'{path} | could not load')
        continue
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    # try a couple of settings to observe robustness
    faces = face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(30,30))
    for (x,y,w,h) in faces:
        cv2.rectangle(img, (x,y), (x+w,y+h), (0,255,0), 2)
    name = os.path.basename(path)
    print(f'{name} | {len(faces)}')
    cv2.imwrite(os.path.join('output', f'detected_{name}'), img)

print('Observation: Haar frontal-face works best on frontal, well-lit faces; performance drops with poor lighting, rotation, or occlusion.')
