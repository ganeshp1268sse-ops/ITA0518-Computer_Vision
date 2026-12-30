import cv2
import os

# Q49: Develop a face-detection program using OpenCV Haar Cascade classifiers and draw bounding boxes around detected faces.
img_path = 'people.jpg'  # replace with your image
img = cv2.imread(img_path)
if img is None:
    raise FileNotFoundError(f'Input image not found: {img_path}')

gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
if face_cascade.empty():
    raise RuntimeError('Failed to load Haar cascade for face detection.')

faces = face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(30, 30))
print(f'Faces detected: {len(faces)}')

for (x, y, w, h) in faces:
    cv2.rectangle(img, (x, y), (x + w, y + h), (0, 255, 0), 2)

os.makedirs('output', exist_ok=True)
cv2.imwrite('output/faces_detected.jpg', img)
print('Saved: output/faces_detected.jpg')

cv2.imshow('Face Detection', img)
cv2.waitKey(0)
cv2.destroyAllWindows()
