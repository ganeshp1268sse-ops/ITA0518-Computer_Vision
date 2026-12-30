import cv2
import os

# Q65: Reverse the order of frames in a video and save the reversed video.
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

print(f'Frames read: {len(frames)}')
if not frames:
    raise RuntimeError('No frames read from video.')

os.makedirs('output', exist_ok=True)
out_path = 'output/reversed.avi'
fourcc = cv2.VideoWriter_fourcc(*'XVID')
writer = cv2.VideoWriter(out_path, fourcc, fps, (w, h))
for frame in reversed(frames):
    writer.write(frame)
writer.release()

print(f'Saved reversed video: {out_path}')
print('Verification hint: first frame of output corresponds to last frame of input.')
