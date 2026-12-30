import cv2
import os

# Q68: Implement OCR on selected video frames and save the extracted text into a text file.
# Requires pytesseract and the Tesseract OCR engine installed on the system.
#   pip install pytesseract
#   (and install Tesseract-OCR; on Windows set pytesseract.pytesseract.tesseract_cmd if needed)

try:
    import pytesseract
except ImportError:
    raise SystemExit('pytesseract is required. Install with: pip install pytesseract')

video_path = 'input.mp4'
cap = cv2.VideoCapture(video_path)
if not cap.isOpened():
    raise FileNotFoundError(f'Could not open video: {video_path}')

os.makedirs('output', exist_ok=True)
frame_no = 0
extracted = []
sample_every = 30  # OCR every 30th frame

while True:
    ret, frame = cap.read()
    if not ret:
        break
    frame_no += 1
    if frame_no % sample_every != 0:
        continue
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    text = pytesseract.image_to_string(gray).strip()
    if text:
        extracted.append(f'--- Frame {frame_no} ---\n{text}\n')
        print(f'Frame {frame_no}: extracted {len(text)} chars')

cap.release()

out_txt = 'output/extracted_text.txt'
with open(out_txt, 'w', encoding='utf-8') as f:
    f.write('\n'.join(extracted) if extracted else 'No text detected.\n')

print(f'Processed frames (sampled every {sample_every}): {len(extracted)} frames with text')
print(f'Saved: {out_txt}')
