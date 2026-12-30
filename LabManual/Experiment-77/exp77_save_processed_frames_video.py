import cv2
import os

# Q77: Save processed video frames as a new video with a suitable frame size and frame rate.
video_path = 'input.mp4'
cap = cv2.VideoCapture(video_path)
if not cap.isOpened():
    raise FileNotFoundError(f'Could not open video: {video_path}')

src_fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
src_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
src_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

# Choose suitable output settings
out_fps = 25.0
out_size = (640, 480)
fourcc = cv2.VideoWriter_fourcc(*'XVID')
os.makedirs('output', exist_ok=True)
out_path = 'output/processed_output.avi'
writer = cv2.VideoWriter(out_path, fourcc, out_fps, out_size)

frame_no = 0
while True:
    ret, frame = cap.read()
    if not ret:
        break
    frame_no += 1
    # example processing: resize + annotate
    processed = cv2.resize(frame, out_size)
    cv2.putText(processed, f'Frame {frame_no}', (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0,255,0), 2)
    writer.write(processed)

cap.release()
writer.release()
print(f'Source: {src_w}x{src_h} @ {src_fps} fps')
print(f'Output: {out_size[0]}x{out_size[1]} @ {out_fps} fps')
print(f'Frames written: {frame_no}')
print(f'Saved: {out_path}')
