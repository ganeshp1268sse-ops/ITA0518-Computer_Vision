import cv2
import os

# Q51: Implement vehicle detection in a video by processing frames and drawing bounding boxes around detected vehicles.
# Uses Haar cascade for cars. Provide a video file named 'cars.mp4' in this folder.
video_path = 'cars.mp4'
cap = cv2.VideoCapture(video_path)
if not cap.isOpened():
    raise FileNotFoundError(f'Could not open video: {video_path}')

car_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_car.xml')
if car_cascade.empty():
    raise RuntimeError('Failed to load haarcascade_car.xml. Ensure OpenCV haarcascades are available.')

frame_no = 0
while True:
    ret, frame = cap.read()
    if not ret:
        break
    frame_no += 1
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    cars = car_cascade.detectMultiScale(gray, 1.1, 2, minSize=(60, 60))
    for (x, y, w, h) in cars:
        cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 255, 255), 2)
    cv2.putText(frame, f'Frame: {frame_no}  Vehicles: {len(cars)}', (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0,255,0), 2)
    cv2.imshow('Vehicle Detection', frame)
    if cv2.waitKey(30) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
print(f'Processed {frame_no} frames.')
