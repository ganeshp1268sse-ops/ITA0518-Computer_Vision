import cv2
import os

# Q53: Create a program that detects faces first and then detects eyes within each face region.
img_path = 'people.jpg'
img = cv2.imread(img_path)
if img is None:
    raise FileNotFoundError(f'Input image not found: {img_path}')

gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
eye_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_eye.xml')

faces = face_cascade.detectMultiScale(gray, 1.1, 5, minSize=(60,60))
print(f'Faces detected: {len(faces)}')
for i, (x, y, w, h) in enumerate(faces, 1):
    cv2.rectangle(img, (x, y), (x+w, y+h), (255, 0, 0), 2)
    roi_gray = gray[y:y+h, x:x+w]
    roi_color = img[y:y+h, x:x+w]
    eyes = eye_cascade.detectMultiScale(roi_gray, 1.1, 10, minSize=(15,15))
    for (ex, ey, ew, eh) in eyes:
        cv2.rectangle(roi_color, (ex, ey), (ex+ew, ey+eh), (0, 255, 0), 2)
    print(f'  Face {i}: {len(eyes)} eye(s)')

os.makedirs('output', exist_ok=True)
cv2.imwrite('output/face_eyes.jpg', img)
print('Saved: output/face_eyes.jpg')
cv2.imshow('Faces then Eyes', img)
cv2.waitKey(0)
cv2.destroyAllWindows()
