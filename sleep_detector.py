import cv2
import pygame
import numpy as np

# Initialize pygame mixer for audio
pygame.mixer.init()

# Load the alarm sound
alarm_sound = pygame.mixer.Sound("ABalarm.mp3")

# Load OpenCV classifiers
face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
eye_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_eye.xml')

# Constants
SLEEP_DURATION = 2
FPS = 30

# Initialize variables
closed_counter = 0
alarm_playing = False

# Start video capture
cap = cv2.VideoCapture(0)

print("Sleep detector started. Press 'q' to quit.")

while True:
    ret, frame = cap.read()
    if not ret:
        break
    
    # Enhance image for better detection
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    gray = cv2.equalizeHist(gray)  # Improve contrast
    
    faces = face_cascade.detectMultiScale(gray, 1.05, 6, minSize=(100, 100))
    
    awake = False
    
    for (x, y, w, h) in faces:
        cv2.rectangle(frame, (x, y), (x+w, y+h), (255, 0, 0), 2)
        
        # Focus on upper half of face for eyes
        roi_gray = gray[y:y+int(h*0.6), x:x+w]
        roi_color = frame[y:y+int(h*0.6), x:x+w]
        
        # Multiple eye detection attempts
        eyes1 = eye_cascade.detectMultiScale(roi_gray, 1.05, 3, minSize=(20, 20))
        eyes2 = eye_cascade.detectMultiScale(roi_gray, 1.1, 2, minSize=(15, 15))
        eyes3 = eye_cascade.detectMultiScale(roi_gray, 1.2, 1, minSize=(10, 10))
        
        # Combine all detected eyes
        all_eyes = []
        for eyes in [eyes1, eyes2, eyes3]:
            if len(eyes) > 0:
                all_eyes.extend(eyes)
        
        if len(all_eyes) > 0:
            awake = True
            for (ex, ey, ew, eh) in all_eyes:
                cv2.rectangle(roi_color, (ex, ey), (ex+ew, ey+eh), (0, 255, 0), 2)
    
    # Sleep detection logic
    if not awake and len(faces) > 0:
        closed_counter += 1
        if closed_counter >= SLEEP_DURATION * FPS and not alarm_playing:
            alarm_sound.play(-1)
            alarm_playing = True
            print("SLEEPING DETECTED! Alarm started.")
    else:
        closed_counter = 0
        if alarm_playing:
            alarm_sound.stop()
            alarm_playing = False
            print("Person is awake. Alarm stopped.")
    
    # Display status
    status = f"Closed: {closed_counter/FPS:.1f}s | Eyes: {len(all_eyes) if 'all_eyes' in locals() else 0}"
    if alarm_playing:
        status += " | ALARM ON"
    
    cv2.putText(frame, status, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
    
    cv2.imshow("Sleep Detector", frame)
    
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# Cleanup
cap.release()
cv2.destroyAllWindows()
pygame.mixer.quit()