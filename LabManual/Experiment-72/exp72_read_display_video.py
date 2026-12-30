import cv2

# Q72: Read a video and display its frames sequentially.
video_path = 'input.mp4'
cap = cv2.VideoCapture(video_path)
if not cap.isOpened():
    raise FileNotFoundError(f'Could not open video: {video_path}')

fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
delay = int(1000 / fps) if fps > 0 else 33
frame_no = 0

while True:
    ret, frame = cap.read()
    if not ret:
        break
    frame_no += 1
    cv2.putText(frame, f'Frame: {frame_no}', (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0,255,0), 2)
    cv2.imshow('Video Playback', frame)
    if cv2.waitKey(delay) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
print(f'Displayed {frame_no} frames.')
