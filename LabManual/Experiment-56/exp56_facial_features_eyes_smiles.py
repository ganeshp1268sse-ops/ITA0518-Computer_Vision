import cv2
import os

# Q56: Develop a facial-feature detection program that marks both eyes and smiles in the detected face regions.
img_path = 'people.jpg'
img = cv2.imread(img_path)
if img is None:
    raise FileNotFoundError(f'Input image not found: {img_path}')

gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
eye_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_eye.xml')
smile_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_smile.xml')

faces = face_cascade.detectMultiScale(gray, 1.1, 5, minSize=(60,60))
print(f'Faces: {len(faces)}')
for (x,y,w,h) in faces:
    cv2.rectangle(img, (x,y),(x+w,y+h),(255,0,0),2)
    roi_gray = gray[y:y+h, x:x+w]
    roi_color = img[y:y+h, x:x+w]
    eyes = eye_cascade.detectMultiScale(roi_gray, 1.1, 10, minSize=(20,20))
    smiles = smile_cascade.detectMultiScale(roi_gray, 1.7, 20, minSize=(25,25))
    for (ex,ey,ew,eh) in eyes:
        cv2.rectangle(roi_color,(ex,ey),(ex+ew,ey+eh),(0,255,0),2)
    for (sx,sy,sw,sh) in smiles:
        cv2.rectangle(roi_color,(sx,sy),(sx+sw,sy+sh),(0,0,255),2)
    print(f'  face ({x},{y},{w},{h}) eyes={len(eyes)} smiles={len(smiles)}')

os.makedirs('output', exist_ok=True)
cv2.imwrite('output/facial_features.jpg', img)
print('Saved: output/facial_features.jpg')
cv2.imshow('Facial Features (eyes=green, smiles=red)', img)
cv2.waitKey(0)
cv2.destroyAllWindows()
