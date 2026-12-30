import cv2
import os

# Q57: Count the number of faces detected in an image and display the count on the output.
img_path = 'people.jpg'
img = cv2.imread(img_path)
if img is None:
    raise FileNotFoundError(f'Input image not found: {img_path}')

gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
faces = face_cascade.detectMultiScale(gray, 1.1, 5, minSize=(30, 30))

count = len(faces)
print(f'Number of faces detected: {count}')

for (x,y,w,h) in faces:
    cv2.rectangle(img, (x,y), (x+w,y+h), (0,255,0), 2)

cv2.putText(img, f'Faces: {count}', (10, 35), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0,0,255), 2)

os.makedirs('output', exist_ok=True)
cv2.imwrite('output/face_count.jpg', img)
print('Saved: output/face_count.jpg')

cv2.imshow('Face Count', img)
cv2.waitKey(0)
cv2.destroyAllWindows()
