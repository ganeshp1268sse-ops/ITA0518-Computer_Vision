import cv2
import os

# Q71: Reverse a video's frame sequence and produce slow motion playback.
video_path = 'input.mp4'
cap = cv2.VideoCapture(video_path)
if not cap.isOpened():
    raise FileNotFoundError(f'Could not open video: {video_path}')

fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

frames = []
while True:
    ret, frame = cap.read()
    if not ret:
        break
    frames.append(frame)
cap.release()

if not frames:
    raise RuntimeError('No frames read.')

os.makedirs('output', exist_ok=True)
out_path = 'output/reversed_slow_motion.avi'
slow_fps = max(1.0, fps / 2)  # half speed = slow motion
fourcc = cv2.VideoWriter_fourcc(*'XVID')
writer = cv2.VideoWriter(out_path, fourcc, slow_fps, (w, h))
for frame in reversed(frames):
    writer.write(frame)
writer.release()

print(f'Frames: {len(frames)}')
print(f'Original FPS: {fps}, Slow-motion FPS: {slow_fps}')
print(f'Saved: {out_path}')
