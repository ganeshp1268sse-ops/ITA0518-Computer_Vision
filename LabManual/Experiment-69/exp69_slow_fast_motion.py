import cv2
import os

# Q69: Create slow-motion and fast-motion versions of a supplied video and save both outputs.
video_path = 'input.mp4'
cap = cv2.VideoCapture(video_path)
if not cap.isOpened():
    raise FileNotFoundError(f'Could not open video: {video_path}')

fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
fourcc = cv2.VideoWriter_fourcc(*'XVID')

os.makedirs('output', exist_ok=True)
slow_path = 'output/slow_motion.avi'
fast_path = 'output/fast_motion.avi'

# Slow motion: write at lower fps (half speed) / also can duplicate frames.
# Fast motion: write at higher fps (double speed) / or skip frames.
slow_writer = cv2.VideoWriter(slow_path, fourcc, max(1.0, fps / 2), (w, h))
fast_writer = cv2.VideoWriter(fast_path, fourcc, fps * 2, (w, h))

frame_no = 0
while True:
    ret, frame = cap.read()
    if not ret:
        break
    frame_no += 1
    slow_writer.write(frame)  # lower fps => slow playback
    # for fast motion also skip every other frame to make it faster
    if frame_no % 2 == 0:
        fast_writer.write(frame)

cap.release()
slow_writer.release()
fast_writer.release()

print(f'Source FPS: {fps}')
print(f'Frames read: {frame_no}')
print(f'Slow motion saved: {slow_path} (fps={max(1.0, fps/2)})')
print(f'Fast motion saved: {fast_path} (fps={fps*2}, every 2nd frame)')
