"""
Doomscrolling Detection Application
Uses computer vision to detect when user is looking down at phone for extended periods
and displays a warning to take a break.
"""

import cv2
import numpy as np
import time
from typing import Tuple, Optional
import platform

# Import MediaPipe with error handling
try:
    import mediapipe as mp
    MP_AVAILABLE = True
except ImportError as e:
    print(f"Error importing MediaPipe: {e}")
    print("Please try: pip uninstall mediapipe tensorflow -y")
    print("Then: pip install mediapipe==0.10.9")
    MP_AVAILABLE = False
    exit(1)

# Try to import winsound for Windows, use fallback for other OS
try:
    import winsound
    SOUND_AVAILABLE = True
except ImportError:
    SOUND_AVAILABLE = False


class DoomscrollDetector:
    """
    Detects doomscrolling behavior by tracking head pose and warning user
    when looking down for extended periods.
    """
    
    def __init__(self, warning_threshold_seconds: int = 3):
        """
        Initialize the doomscroll detector.
        
        Args:
            warning_threshold_seconds: Time in seconds before warning is triggered
        """
        # MediaPipe Face Mesh for detailed facial landmarks
        self.mp_face_mesh = mp.solutions.face_mesh
        self.face_mesh = self.mp_face_mesh.FaceMesh(
            max_num_faces=1,
            refine_landmarks=True,
            min_detection_confidence=0.3,  # Lower threshold for better detection
            min_tracking_confidence=0.3    # Lower threshold for better tracking
        )
        
        # MediaPipe drawing utilities for visualization
        self.mp_drawing = mp.solutions.drawing_utils
        self.drawing_spec = self.mp_drawing.DrawingSpec(thickness=1, circle_radius=1)
        
        # Detection parameters
        self.warning_threshold = warning_threshold_seconds
        self.downward_angle_threshold = 15  # Degrees - head tilted down threshold
        
        # Face tracking for when looking at phone (face disappears)
        self.last_face_seen_time = None
        self.face_lost_threshold = 1.0  # If face lost for 1+ seconds, assume looking at phone
        self.was_face_detected_recently = False
        
        # Timer state
        self.looking_down_start_time = None
        self.is_looking_down = False
        self.warning_active = False
        
        # Warning display parameters
        self.last_beep_time = 0
        self.beep_interval = 0.15  # RAPID beeping - every 0.15 seconds for pure chaos
        self.beep_counter = 0  # For alternating siren patterns
        
    def get_head_pose(self, landmarks, image_shape) -> Tuple[float, float, float]:
        """
        Estimate head pose (pitch, yaw, roll) from facial landmarks.
        
        The pitch angle tells us if the head is tilted up or down:
        - Negative pitch: looking up
        - Positive pitch: looking down
        
        Args:
            landmarks: MediaPipe face mesh landmarks
            image_shape: Shape of the input image (height, width, channels)
            
        Returns:
            Tuple of (pitch, yaw, roll) angles in degrees
        """
        img_h, img_w = image_shape[:2]
        
        # Key facial landmarks for 3D head pose estimation
        # These indices correspond to specific facial features in MediaPipe Face Mesh
        # Nose tip
        nose_tip = landmarks[1]
        # Chin
        chin = landmarks[152]
        # Left eye outer corner
        left_eye = landmarks[33]
        # Right eye outer corner
        right_eye = landmarks[263]
        # Left mouth corner
        left_mouth = landmarks[61]
        # Right mouth corner
        right_mouth = landmarks[291]
        # Forehead center
        forehead = landmarks[10]
        
        # Convert normalized landmarks to pixel coordinates
        def to_pixel_coords(landmark):
            return np.array([landmark.x * img_w, landmark.y * img_h])
        
        nose_2d = to_pixel_coords(nose_tip)
        chin_2d = to_pixel_coords(chin)
        left_eye_2d = to_pixel_coords(left_eye)
        right_eye_2d = to_pixel_coords(right_eye)
        forehead_2d = to_pixel_coords(forehead)
        
        # Calculate pitch (up/down tilt) using nose-chin vertical relationship
        # When looking down, chin moves closer to nose in Y-axis
        vertical_distance = chin_2d[1] - nose_2d[1]
        face_height = chin_2d[1] - forehead_2d[1]
        
        # Normalize the vertical distance by face height to be scale-independent
        if face_height > 0:
            normalized_vertical = vertical_distance / face_height
            # Convert to pitch angle (empirically calibrated)
            # Higher normalized_vertical means looking down (positive pitch)
            pitch = (normalized_vertical - 0.5) * 60  # Scale to reasonable degree range
        else:
            pitch = 0
        
        # Calculate yaw (left/right turn) using eye positions
        eye_center_x = (left_eye_2d[0] + right_eye_2d[0]) / 2
        nose_x = nose_2d[0]
        face_width = abs(right_eye_2d[0] - left_eye_2d[0])
        
        if face_width > 0:
            horizontal_offset = (nose_x - eye_center_x) / face_width
            yaw = horizontal_offset * 60
        else:
            yaw = 0
        
        # Calculate roll (head tilt left/right) using eye alignment
        eye_angle = np.arctan2(
            right_eye_2d[1] - left_eye_2d[1],
            right_eye_2d[0] - left_eye_2d[0]
        )
        roll = np.degrees(eye_angle)
        
        return pitch, yaw, roll
    
    def detect_face_and_pose(self, frame) -> Optional[Tuple[float, float, float]]:
        """
        Detect face in frame and estimate head pose.
        
        Args:
            frame: Input image frame from webcam
            
        Returns:
            Tuple of (pitch, yaw, roll) if face detected, None otherwise
        """
        # Convert BGR to RGB for MediaPipe
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        
        # Process the frame with MediaPipe Face Mesh
        results = self.face_mesh.process(rgb_frame)
        
        if results.multi_face_landmarks:
            # Get the first (and only) face
            face_landmarks = results.multi_face_landmarks[0]
            
            # Extract landmark coordinates
            landmarks = face_landmarks.landmark
            
            # Calculate head pose
            pitch, yaw, roll = self.get_head_pose(landmarks, frame.shape)
            
            # Optional: Draw face mesh on frame for debugging
            # self.mp_drawing.draw_landmarks(
            #     frame,
            #     face_landmarks,
            #     self.mp_face_mesh.FACEMESH_TESSELATION,
            #     self.drawing_spec,
            #     self.drawing_spec
            # )
            
            return pitch, yaw, roll
        
        return None
    
    def update_doomscroll_timer(self, is_looking_down: bool) -> bool:
        """
        Update the timer logic for doomscroll detection.
        
        Timer behavior:
        - Starts counting when user looks down
        - Resets when user looks up or no face detected
        - Triggers warning after threshold time
        
        Args:
            is_looking_down: Boolean indicating if user is currently looking down
            
        Returns:
            True if warning should be displayed, False otherwise
        """
        current_time = time.time()
        
        if is_looking_down:
            if not self.is_looking_down:
                # User just started looking down
                self.looking_down_start_time = current_time
                self.is_looking_down = True
                self.warning_active = False
            else:
                # User is still looking down - check elapsed time
                elapsed_time = current_time - self.looking_down_start_time
                if elapsed_time >= self.warning_threshold:
                    self.warning_active = True
        else:
            # User is looking up or no face detected - reset timer
            self.is_looking_down = False
            self.looking_down_start_time = None
            self.warning_active = False
        
        return self.warning_active
    
    def play_warning_sound(self):
        """
        Play an EXTREMELY LOUD and CREEPY warning siren (platform-dependent).
        Uses multiple alternating frequencies for maximum psychological impact.
        """
        current_time = time.time()
        
        if current_time - self.last_beep_time >= self.beep_interval:
            if SOUND_AVAILABLE and platform.system() == 'Windows':
                # Create terrifying alternating siren pattern
                # Cycles through multiple frequencies for disturbing effect
                frequencies = [2000, 1200, 2500, 800, 2200, 1000, 2800, 600]
                freq = frequencies[self.beep_counter % len(frequencies)]
                
                # LONG duration for maximum annoyance
                winsound.Beep(freq, 300)  # 300ms - much longer and more jarring
                
                self.beep_counter += 1
                
                # Every 4th beep, do a DOUBLE BEEP for extra chaos
                if self.beep_counter % 4 == 0:
                    time.sleep(0.05)
                    winsound.Beep(3000, 150)  # High-pitched screech
                    
            elif platform.system() == 'Darwin':  # macOS
                import os
                # Alternate between different system sounds for variety
                sounds = [
                    'afplay /System/Library/Sounds/Sosumi.aiff &',
                    'afplay /System/Library/Sounds/Funk.aiff &',
                    'afplay /System/Library/Sounds/Glass.aiff &'
                ]
                os.system(sounds[self.beep_counter % len(sounds)])
                self.beep_counter += 1
            else:  # Linux and others
                # Multiple rapid beeps
                print('\a\a\a\a\a')  # 5 bells for maximum annoyance
            
            self.last_beep_time = current_time
    
    def draw_overlay(self, frame, pitch: float, show_warning: bool, elapsed_time: float):
        """
        Draw information overlay on the frame.
        
        Args:
            frame: Image frame to draw on
            pitch: Current pitch angle
            show_warning: Whether to show the warning message
            elapsed_time: Time spent looking down
        """
        height, width = frame.shape[:2]
        
        # Semi-transparent overlay for text background
        overlay = frame.copy()
        
        if show_warning:
            # CREEPY HORROR MOVIE EFFECT - Multiple overlapping warnings
            flash = int(time.time() * 5) % 2 == 0  # Flash 5 times per second - rapid
            pulse = int(time.time() * 10) % 2 == 0  # Pulse effect
            
            # Disturbing warning messages that rotate
            creepy_messages = [
                ("🚨 THEY ARE WATCHING YOU SCROLL 🚨", "STOP. NOW. BEFORE IT'S TOO LATE."),
                ("⚠️ YOUR TIME IS BEING STOLEN ⚠️", "WAKE UP. PUT THE PHONE DOWN."),
                ("🔴 DOPAMINE TRAP ACTIVATED 🔴", "YOU ARE BEING CONTROLLED. RESIST."),
                ("☠️ STOP WASTING YOUR LIFE ☠️", "EVERY SECOND COUNTS. LOOK UP NOW."),
                ("👁️ WE SEE YOU SCROLLING 👁️", "BREAK FREE FROM THE SCREEN.")
            ]
            
            # Rotate through creepy messages
            msg_index = int(time.time() * 0.5) % len(creepy_messages)
            warning_text, warning_text2 = creepy_messages[msg_index]
            
            # CREEPY flashing background - red, black, yellow cycle
            if pulse:
                bg_color = (0, 0, 0)  # Pure black - horror movie style
            elif flash:
                bg_color = (0, 0, 255)  # Blood red
            else:
                bg_color = (0, 255, 255)  # Yellow warning
            
            # Multiple overlapping rectangles for glitch effect
            cv2.rectangle(overlay, (0, height//2 - 120), (width, height//2 + 120), 
                         bg_color, -1)
            
            # Add random "glitch" bars for extra creepiness
            if int(time.time() * 20) % 3 == 0:
                glitch_y = np.random.randint(0, height)
                cv2.rectangle(overlay, (0, glitch_y), (width, glitch_y + 10), 
                             (255, 255, 255), -1)
            
            frame = cv2.addWeighted(overlay, 0.9, frame, 0.1, 0)  # Very heavy overlay
            
            # Draw warning text - MASSIVE and imposing
            font = cv2.FONT_HERSHEY_DUPLEX
            font_scale = 1.8  # Even bigger
            thickness = 5  # Extra thick
            
            # First line - with glitch effect
            (text_width, text_height), _ = cv2.getTextSize(
                warning_text, font, font_scale, thickness
            )
            text_x = (width - text_width) // 2
            text_y = height // 2 - 30
            
            # Random offset for glitch effect
            glitch_offset = np.random.randint(-3, 4) if pulse else 0
            
            # Draw text with THICK outline (horror movie style)
            cv2.putText(frame, warning_text, (text_x + glitch_offset, text_y), font, 
                       font_scale, (0, 0, 0), thickness + 4)  # Thick black outline
            
            # Draw main text in white or red
            text_color = (255, 255, 255) if flash else (0, 0, 255)
            cv2.putText(frame, warning_text, (text_x + glitch_offset, text_y), font, 
                       font_scale, text_color, thickness)
            
            # Second line - pulsing
            font_scale2 = 1.4
            (text_width2, text_height2), _ = cv2.getTextSize(
                warning_text2, font, font_scale2, thickness
            )
            text_x2 = (width - text_width2) // 2
            text_y2 = height // 2 + 50
            
            glitch_offset2 = np.random.randint(-2, 3) if not pulse else 0
            
            cv2.putText(frame, warning_text2, (text_x2 + glitch_offset2, text_y2), font, 
                       font_scale2, (0, 0, 0), thickness + 4)  # Thick outline
            cv2.putText(frame, warning_text2, (text_x2 + glitch_offset2, text_y2), font, 
                       font_scale2, (255, 255, 255), thickness)
            
            # Add skull emoji or eyes at random positions for creepiness
            if int(time.time() * 4) % 5 == 0:
                skull_text = "👁️" * 10
                cv2.putText(frame, skull_text, (10, height - 60), font,
                           1.0, (255, 255, 255), 2)
        
        # Draw status information (top-left corner)
        status_font = cv2.FONT_HERSHEY_SIMPLEX
        status_scale = 0.7
        status_thickness = 2
        
        # Pitch angle
        pitch_text = f"Pitch: {pitch:.1f}°"
        cv2.putText(frame, pitch_text, (10, 30), status_font, 
                   status_scale, (0, 255, 0), status_thickness)
        
        # Looking down status
        if self.is_looking_down:
            status_text = f"Looking Down: {elapsed_time:.1f}s / {self.warning_threshold}s"
            color = (0, 165, 255) if not show_warning else (0, 0, 255)
        else:
            status_text = "Status: Normal"
            color = (0, 255, 0)
        
        cv2.putText(frame, status_text, (10, 60), status_font, 
                   status_scale, color, status_thickness)
        
        # Instructions
        instructions = "Press 'q' to quit"
        cv2.putText(frame, instructions, (10, height - 20), status_font, 
                   0.6, (200, 200, 200), 1)
        
        return frame
    
    def draw_overlay_no_face(self, frame, show_warning: bool, elapsed_time: float, 
                            time_since_face_seen: float):
        """
        Draw information overlay when face is not visible (looking at phone).
        
        Args:
            frame: Image frame to draw on
            show_warning: Whether to show the warning message
            elapsed_time: Time spent looking down
            time_since_face_seen: Time since face was last detected
        """
        height, width = frame.shape[:2]
        
        # Semi-transparent overlay for text background
        overlay = frame.copy()
        
        if show_warning:
            # CREEPY HORROR MOVIE EFFECT - Multiple overlapping warnings
            flash = int(time.time() * 5) % 2 == 0  # Flash 5 times per second - rapid
            pulse = int(time.time() * 10) % 2 == 0  # Pulse effect
            
            # Disturbing warning messages that rotate
            creepy_messages = [
                ("🚨 THEY ARE WATCHING YOU SCROLL 🚨", "STOP. NOW. BEFORE IT'S TOO LATE."),
                ("⚠️ YOUR TIME IS BEING STOLEN ⚠️", "WAKE UP. PUT THE PHONE DOWN."),
                ("🔴 DOPAMINE TRAP ACTIVATED 🔴", "YOU ARE BEING CONTROLLED. RESIST."),
                ("☠️ STOP WASTING YOUR LIFE ☠️", "EVERY SECOND COUNTS. LOOK UP NOW."),
                ("👁️ WE SEE YOU SCROLLING 👁️", "BREAK FREE FROM THE SCREEN.")
            ]
            
            # Rotate through creepy messages
            msg_index = int(time.time() * 0.5) % len(creepy_messages)
            warning_text, warning_text2 = creepy_messages[msg_index]
            
            # CREEPY flashing background - red, black, yellow cycle
            if pulse:
                bg_color = (0, 0, 0)  # Pure black - horror movie style
            elif flash:
                bg_color = (0, 0, 255)  # Blood red
            else:
                bg_color = (0, 255, 255)  # Yellow warning
            
            # Multiple overlapping rectangles for glitch effect
            cv2.rectangle(overlay, (0, height//2 - 120), (width, height//2 + 120), 
                         bg_color, -1)
            
            # Add random "glitch" bars for extra creepiness
            if int(time.time() * 20) % 3 == 0:
                glitch_y = np.random.randint(0, height)
                cv2.rectangle(overlay, (0, glitch_y), (width, glitch_y + 10), 
                             (255, 255, 255), -1)
            
            frame = cv2.addWeighted(overlay, 0.9, frame, 0.1, 0)  # Very heavy overlay
            
            # Draw warning text - MASSIVE and imposing
            font = cv2.FONT_HERSHEY_DUPLEX
            font_scale = 1.8  # Even bigger
            thickness = 5  # Extra thick
            
            # First line - with glitch effect
            (text_width, text_height), _ = cv2.getTextSize(
                warning_text, font, font_scale, thickness
            )
            text_x = (width - text_width) // 2
            text_y = height // 2 - 30
            
            # Random offset for glitch effect
            glitch_offset = np.random.randint(-3, 4) if pulse else 0
            
            # Draw text with THICK outline (horror movie style)
            cv2.putText(frame, warning_text, (text_x + glitch_offset, text_y), font, 
                       font_scale, (0, 0, 0), thickness + 4)  # Thick black outline
            
            # Draw main text in white or red
            text_color = (255, 255, 255) if flash else (0, 0, 255)
            cv2.putText(frame, warning_text, (text_x + glitch_offset, text_y), font, 
                       font_scale, text_color, thickness)
            
            # Second line - pulsing
            font_scale2 = 1.4
            (text_width2, text_height2), _ = cv2.getTextSize(
                warning_text2, font, font_scale2, thickness
            )
            text_x2 = (width - text_width2) // 2
            text_y2 = height // 2 + 50
            
            glitch_offset2 = np.random.randint(-2, 3) if not pulse else 0
            
            cv2.putText(frame, warning_text2, (text_x2 + glitch_offset2, text_y2), font, 
                       font_scale2, (0, 0, 0), thickness + 4)  # Thick outline
            cv2.putText(frame, warning_text2, (text_x2 + glitch_offset2, text_y2), font, 
                       font_scale2, (255, 255, 255), thickness)
            
            # Add skull emoji or eyes at random positions for creepiness
            if int(time.time() * 4) % 5 == 0:
                skull_text = "👁️" * 10
                cv2.putText(frame, skull_text, (10, height - 60), font,
                           1.0, (255, 255, 255), 2)
        
        # Draw status information (top-left corner)
        status_font = cv2.FONT_HERSHEY_SIMPLEX
        status_scale = 0.7
        status_thickness = 2
        
        # Status - looking at phone
        status_text = "📱 LOOKING AT PHONE DETECTED"
        cv2.putText(frame, status_text, (10, 30), status_font, 
                   status_scale, (0, 165, 255), status_thickness)
        
        # Timer status
        if self.is_looking_down:
            timer_text = f"Time on phone: {elapsed_time:.1f}s / {self.warning_threshold}s"
            color = (0, 165, 255) if not show_warning else (0, 0, 255)
        else:
            timer_text = f"Face lost for: {time_since_face_seen:.1f}s"
            color = (0, 255, 255)
        
        cv2.putText(frame, timer_text, (10, 60), status_font, 
                   status_scale, color, status_thickness)
        
        # Instructions
        instructions = "Press 'q' to quit"
        cv2.putText(frame, instructions, (10, height - 20), status_font, 
                   0.6, (200, 200, 200), 1)
        
        return frame
    
    def run(self):
        """
        Main loop - capture video and run doomscroll detection.
        """
        # Initialize webcam
        cap = cv2.VideoCapture(0)
        
        if not cap.isOpened():
            print("Error: Could not open webcam")
            return
        
        print("Doomscroll Detector Started! [AGGRESSIVE MODE]")
        print(f"⚠️ WARNING TRIGGERS AFTER ONLY {self.warning_threshold} SECONDS! ⚠️")
        print("Press 'q' to quit")
        
        while True:
            ret, frame = cap.read()
            if not ret:
                print("Error: Could not read frame")
                break
            
            # Flip frame horizontally for mirror effect
            frame = cv2.flip(frame, 1)
            
            # Detect face and get head pose
            pose = self.detect_face_and_pose(frame)
            
            current_time = time.time()
            
            if pose is not None:
                # Face detected - update tracking
                self.last_face_seen_time = current_time
                self.was_face_detected_recently = True
                
                pitch, yaw, roll = pose
                
                # Check if user is looking down
                # Positive pitch = looking down
                is_looking_down = pitch > self.downward_angle_threshold
                
                # Update timer and check if warning should be shown
                show_warning = self.update_doomscroll_timer(is_looking_down)
                
                # Calculate elapsed time
                elapsed_time = 0
                if self.looking_down_start_time is not None:
                    elapsed_time = current_time - self.looking_down_start_time
                
                # Play warning sound if needed
                if show_warning:
                    self.play_warning_sound()
                
                # Draw overlay with information
                frame = self.draw_overlay(frame, pitch, show_warning, elapsed_time)
            else:
                # No face detected
                # Check if face was recently visible (within last second)
                if self.last_face_seen_time is not None:
                    time_since_face_seen = current_time - self.last_face_seen_time
                    
                    if time_since_face_seen > self.face_lost_threshold:
                        # Face has been gone for a while - likely looking down at phone!
                        is_looking_down_at_phone = True
                        
                        # Update timer with "looking at phone" state
                        show_warning = self.update_doomscroll_timer(is_looking_down_at_phone)
                        
                        # Calculate elapsed time
                        elapsed_time = 0
                        if self.looking_down_start_time is not None:
                            elapsed_time = current_time - self.looking_down_start_time
                        
                        # Play warning sound if needed
                        if show_warning:
                            self.play_warning_sound()
                        
                        # Draw overlay showing "Looking at phone" status
                        frame = self.draw_overlay_no_face(frame, show_warning, elapsed_time, 
                                                          time_since_face_seen)
                    else:
                        # Face just disappeared - give grace period
                        cv2.putText(frame, "Searching for face...", (10, 30), 
                                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
                else:
                    # Face never detected yet
                    cv2.putText(frame, "No face detected - Position yourself in frame", (10, 30), 
                               cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
                    # Reset timer if never detected
                    self.update_doomscroll_timer(False)
            
            # Display the frame
            cv2.imshow('Doomscroll Detector', frame)
            
            # Check for quit command
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
        
        # Cleanup
        cap.release()
        cv2.destroyAllWindows()
        self.face_mesh.close()


def main():
    """
    Entry point for the application.
    """
    # Create detector with 3 second warning threshold (AGGRESSIVE MODE!)
    detector = DoomscrollDetector(warning_threshold_seconds=3)
    
    # Run the detection loop
    detector.run()


if __name__ == "__main__":
    main()
