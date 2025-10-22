import cv2
import time
import numpy as np

cap = cv2.VideoCapture(0)
fourcc = cv2.VideoWriter_fourcc(*'mp4v')
fps = 20
frame_width = int(cap.get(3))
frame_height = int(cap.get(4))

def detect_motion(prev, curr, threshold=50000):
    diff = cv2.absdiff(prev, curr)
    gray = cv2.cvtColor(diff, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (5,5), 0)
    _, thresh = cv2.threshold(blur, 20, 255, cv2.THRESH_BINARY)
    return np.sum(thresh) > threshold

ret, prev_frame = cap.read()
motion_recording = False
video_writer = None
start_time = None
segment_count = 0

try:
    while True:
        ret, frame = cap.read()
        if not ret:
            break

        if detect_motion(prev_frame, frame):
            if not motion_recording:
                segment_count += 1
                filename = f"motion_segment_{segment_count}.mp4"
                video_writer = cv2.VideoWriter(filename, fourcc, fps, (frame_width, frame_height))
                start_time = time.time()
                motion_recording = True
                print(f"Motion detected! Recording {filename}")

        if motion_recording:
            video_writer.write(frame)
            if time.time() - start_time >= 10:
                video_writer.release()
                print(f"Saved segment {segment_count}")
                motion_recording = False

        prev_frame = frame.copy()

        cv2.imshow('Webcam', frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

finally:
    if video_writer and motion_recording:
        video_writer.release()
    cap.release()
    cv2.destroyAllWindows()