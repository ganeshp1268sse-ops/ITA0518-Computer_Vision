import cv2
import os

# Q76: Change a video's playback speed by adjusting frame timing or frame sampling, then compare the outputs.
video_path = 'input.mp4'
cap = cv2.VideoCapture(video_path)
if not cap.isOpened():
    raise FileNotFoundError(f'Could not open video: {video_path}')

fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
fourcc = cv2.VideoWriter_fourcc(*'XVID')
os.makedirs('output', exist_ok=True)

# Method A: adjust frame timing (write same frames at different FPS)
slow = cv2.VideoWriter('output/slow_timing.avi', fourcc, max(1.0, fps/2), (w,h))
fast = cv2.VideoWriter('output/fast_timing.avi', fourcc, fps*2, (w,h))
# Method B: frame sampling (skip/duplicate) at original fps
sampled_fast = cv2.VideoWriter('output/fast_sampling.avi', fourcc, fps, (w,h))

frame_no = 0
while True:
    ret, frame = cap.read()
    if not ret:
        break
    frame_no += 1
    slow.write(frame)
    fast.write(frame)
    if frame_no % 2 == 0:
        sampled_fast.write(frame)  # skip every other frame

cap.release(); slow.release(); fast.release(); sampled_fast.release()
print(f'Source FPS: {fps}, frames: {frame_no}')
print('Saved: output/slow_timing.avi (fps halved)')
print('Saved: output/fast_timing.avi (fps doubled)')
print('Saved: output/fast_sampling.avi (every 2nd frame, original fps)')
print('Comparison: timing changes playback rate; sampling drops frames (choppier but shorter).')
