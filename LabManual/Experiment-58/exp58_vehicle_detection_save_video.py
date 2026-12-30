import cv2
import os

# Q58: Implement vehicle detection on a video and save the processed frames to an output video file.
video_path = 'cars.mp4'
cap = cv2.VideoCapture(video_path)
if not cap.isOpened():
    raise FileNotFoundError(f'Could not open video: {video_path}')

car_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_car.xml')
if car_cascade.empty():
    raise RuntimeError('Failed to load haarcascade_car.xml')

fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

os.makedirs('output', exist_ok=True)
out_path = 'output/vehicles_detected.avi'
fourcc = cv2.VideoWriter_fourcc(*'XVID')
writer = cv2.VideoWriter(out_path, fourcc, fps, (w, h))

frame_no = 0
while True:
    ret, frame = cap.read()
    if not ret:
        break
    frame_no += 1
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    cars = car_cascade.detectMultiScale(gray, 1.1, 2, minSize=(60,60))
    for (x,y,ww,hh) in cars:
        cv2.rectangle(frame, (x,y), (x+ww, y+hh), (0,255,255), 2)
    cv2.putText(frame, f'Vehicles: {len(cars)}', (10,30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0,255,0), 2)
    writer.write(frame)

cap.release()
writer.release()
print(f'Processed {frame_no} frames.')
print(f'Saved output video: {out_path}')
