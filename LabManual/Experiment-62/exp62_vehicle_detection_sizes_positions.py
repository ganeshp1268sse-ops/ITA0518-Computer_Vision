import cv2
import os

# Q62: Test vehicle detection on frames with vehicles at different sizes and positions and record the results.
video_path = 'cars.mp4'
cap = cv2.VideoCapture(video_path)
if not cap.isOpened():
    raise FileNotFoundError(f'Could not open video: {video_path}')

car_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_car.xml')
if car_cascade.empty():
    raise RuntimeError('Failed to load haarcascade_car.xml')

os.makedirs('output', exist_ok=True)
frame_no = 0
records = []
while True:
    ret, frame = cap.read()
    if not ret:
        break
    frame_no += 1
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    cars = car_cascade.detectMultiScale(gray, 1.1, 2, minSize=(40, 40))
    for (x,y,w,h) in cars:
        cv2.rectangle(frame,(x,y),(x+w,y+h),(0,255,255),2)
        records.append((frame_no, x, y, w, h))
    if frame_no % 30 == 0:
        cv2.imwrite(f'output/frame_{frame_no:04d}.jpg', frame)
    if frame_no >= 300:  # limit for lab run
        break

cap.release()
# write a small report
report_path = 'output/detection_report.txt'
with open(report_path, 'w', encoding='utf-8') as f:
    f.write('frame,x,y,w,h\n')
    for r in records:
        f.write(','.join(map(str,r)) + '\n')
print(f'Processed {frame_no} frames. Detections recorded: {len(records)}')
print(f'Report saved: {report_path}')
print('Observation: Smaller or distant vehicles and partially occluded vehicles may be missed or produce varying box sizes.')
