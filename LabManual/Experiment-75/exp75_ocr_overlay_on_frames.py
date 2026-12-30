import cv2
import os

# Q75: Extract text from video frames using OCR and overlay the recognized text on the corresponding frames.
# Requires: pip install pytesseract and Tesseract OCR installed.
try:
    import pytesseract
except ImportError:
    raise SystemExit('pytesseract is required. Install with: pip install pytesseract')

video_path = 'input.mp4'
cap = cv2.VideoCapture(video_path)
if not cap.isOpened():
    raise FileNotFoundError(f'Could not open video: {video_path}')

fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
os.makedirs('output', exist_ok=True)
fourcc = cv2.VideoWriter_fourcc(*'XVID')
writer = cv2.VideoWriter('output/ocr_overlay.avi', fourcc, fps, (w, h))

frame_no = 0
while True:
    ret, frame = cap.read()
    if not ret:
        break
    frame_no += 1
    if frame_no % 30 == 0:  # OCR every 30th frame
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        text = pytesseract.image_to_string(gray).strip()
        text = ' '.join(text.split())[:80]
    else:
        text = ''
    if text:
        cv2.putText(frame, f'OCR: {text}', (10, h-20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,0,255), 2)
        print(f'Frame {frame_no}: {text}')
    writer.write(frame)

cap.release()
writer.release()
print('Saved: output/ocr_overlay.avi')
