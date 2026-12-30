import cv2
import os

# Q79: Reverse a video and verify that the final frame of the source becomes the first frame of the output.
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
# Save first/last of source for verification
cv2.imwrite('output/source_first.jpg', frames[0])
cv2.imwrite('output/source_last.jpg', frames[-1])

out_path = 'output/reversed.avi'
fourcc = cv2.VideoWriter_fourcc(*'XVID')
writer = cv2.VideoWriter(out_path, fourcc, fps, (w, h))
for frame in reversed(frames):
    writer.write(frame)
writer.release()

# Verify by reading the reversed video
cap2 = cv2.VideoCapture(out_path)
ret, out_first = cap2.read()
# get last frame of output
out_last = None
while True:
    ret2, f = cap2.read()
    if not ret2:
        break
    out_last = f
cap2.release()

# Compare: source last should equal output first
import numpy as np
same_first = np.array_equal(frames[-1], out_first) if out_first is not None else False
same_last = np.array_equal(frames[0], out_last) if out_last is not None else False
print(f'Total frames: {len(frames)}')
print(f'Source last == Output first: {same_first}')
print(f'Source first == Output last: {same_last}')
print(f'Saved: {out_path}, output/source_first.jpg, output/source_last.jpg')
