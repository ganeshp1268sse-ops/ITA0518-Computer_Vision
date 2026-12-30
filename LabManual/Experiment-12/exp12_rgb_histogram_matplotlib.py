import cv2
import matplotlib.pyplot as plt
import os

# Q12: Calculate and display RGB intensity histograms using OpenCV and Matplotlib.
img = cv2.imread('astronaut.jpg')
if img is None:
    raise FileNotFoundError('Input image not found: astronaut.jpg')

colors = ('b', 'g', 'r')
labels = ('Blue', 'Green', 'Red')

plt.figure(figsize=(10, 5))
for i, (color, label) in enumerate(zip(colors, labels)):
    hist = cv2.calcHist([img], [i], None, [256], [0, 256])
    plt.plot(hist, color=color, label=label)
    print(f'{label} channel: min={int(hist.argmin())}, max_freq_at={int(hist.argmax())}, total_pixels={int(hist.sum())}')

plt.title('RGB Intensity Histograms')
plt.xlabel('Pixel Intensity')
plt.ylabel('Frequency')
plt.xlim([0, 256])
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()

os.makedirs('output', exist_ok=True)
plt.savefig('output/rgb_histogram.png', dpi=150)
print('Saved: output/rgb_histogram.png')
plt.show()
