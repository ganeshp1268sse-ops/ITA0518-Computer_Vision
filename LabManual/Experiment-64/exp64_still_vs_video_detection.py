import cv2
import os

# Q64: Compare object detection on a still image with object detection across a sequence of video frames.
# Still image detection
img_path = 'people.jpg'
img = cv2.imread(img_path)
face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
if face_cascade.empty():
    raise RuntimeError('Failed to load face cascade.')

if img is None:
    print(f'Still image not found: {img_path} (skipping still-image part)')
    still_count = None
else:
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray, 1.1, 5, minSize=(30,30))
    still_count = len(faces)
    for (x,y,w,h) in faces:
        cv2.rectangle(img,(x,y),(x+w,y+h),(0,255,0),2)
    os.makedirs('output', exist_ok=True)
    cv2.imwrite('output/still_detection.jpg', img)
    print(f'Still image detections: {still_count}')

# Video detection (frame sequence)
video_path = 'people.mp4'
cap = cv2.VideoCapture(video_path)
if not cap.isOpened():
    print(f'Video not found: {video_path} (skipping video part)')
else:
    frame_no = 0
    counts = []
    os.makedirs('output', exist_ok=True)
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        frame_no += 1
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = face_cascade.detectMultiScale(gray, 1.1, 5, minSize=(30,30))
        counts.append(len(faces))
        for (x,y,w,h) in faces:
            cv2.rectangle(frame,(x,y),(x+w,y+h),(255,0,0),2)
        if frame_no % 30 == 0:
            cv2.imwrite(f'output/video_frame_{frame_no:04d}.jpg', frame)
        if frame_no >= 150:
            break
    cap.release()
    if counts:
        print(f'Video frames processed: {len(counts)}')
        print(f'Video detections per frame: min={min(counts)}, max={max(counts)}, avg={sum(counts)/len(counts):.2f}')
    print('Observation: Video detection varies frame-to-frame due to motion/blur/pose; still image is a single snapshot.')
