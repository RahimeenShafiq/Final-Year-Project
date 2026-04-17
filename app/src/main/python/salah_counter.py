import mediapipe as mp
import numpy as np

class SalahCounter:
    def __init__(self):
        self.mp_pose = mp.solutions.pose
        self.mp_hands = mp.solutions.hands

        self.pose = self.mp_pose.Pose(
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5
        )
        self.hands = self.mp_hands.Hands(
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5,
            max_num_hands=2
        )

        self.rakat_count = 0
        self.started = False
        self.sujood_count = 0
        self.last_sujood_frame = 0
        self.FRAME_GAP = 30
        self.status = "Raise hands for Takbeer..."
        self.frame_counter = 0

    def detect_takbeer(self, hand_results, landmarks):
        if not hand_results.multi_hand_landmarks or len(hand_results.multi_hand_landmarks) < 2:
            return False

        left_shoulder = landmarks[self.mp_pose.PoseLandmark.LEFT_SHOULDER]
        right_shoulder = landmarks[self.mp_pose.PoseLandmark.RIGHT_SHOULDER]
        hands_raised = 0

        for hand_landmarks in hand_results.multi_hand_landmarks:
            wrist = hand_landmarks.landmark[self.mp_hands.HandLandmark.WRIST]
            if wrist.y < left_shoulder.y or wrist.y < right_shoulder.y:
                hands_raised += 1

        return hands_raised >= 2

    def detect_sujood(self, landmarks, hand_results):
        if not hand_results.multi_hand_landmarks:
            return False

        nose = landmarks[self.mp_pose.PoseLandmark.NOSE]
        hip_y = (landmarks[self.mp_pose.PoseLandmark.LEFT_HIP].y +
                 landmarks[self.mp_pose.PoseLandmark.RIGHT_HIP].y) / 2

        if nose.y - hip_y > 0.15:
            for hand_landmarks in hand_results.multi_hand_landmarks:
                wrist = hand_landmarks.landmark[self.mp_hands.HandLandmark.WRIST]
                if wrist.y > hip_y:
                    return True
        return False

    def detect_left_salam(self, landmarks):
        nose = landmarks[self.mp_pose.PoseLandmark.NOSE]
        left_shoulder = landmarks[self.mp_pose.PoseLandmark.LEFT_SHOULDER]
        right_shoulder = landmarks[self.mp_pose.PoseLandmark.RIGHT_SHOULDER]
        shoulder_center_x = (left_shoulder.x + right_shoulder.x) / 2

        if nose.x - shoulder_center_x < -0.05:
            return True
        return False

    def process_frame(self, frame_data, width, height):
        """
        Process camera frame from Android
        frame_data: list of integers (RGB pixel data)
        width, height: frame dimensions
        Returns: dictionary with results
        """
        try:
            # Convert list to numpy array
            frame_array = np.array(frame_data, dtype=np.uint8)
            frame = frame_array.reshape((height, width, 3))

            # Process with MediaPipe
            pose_results = self.pose.process(frame)
            hand_results = self.hands.process(frame)
            self.frame_counter += 1

            if pose_results.pose_landmarks:
                landmarks = pose_results.pose_landmarks.landmark

                if not self.started:
                    if self.detect_takbeer(hand_results, landmarks):
                        self.started = True
                        self.rakat_count = 0
                        self.sujood_count = 0
                        self.last_sujood_frame = 0
                        self.status = "Started"
                    else:
                        self.status = "Raise hands for Takbeer..."

                if self.started:
                    if self.detect_sujood(landmarks, hand_results) and \
                       self.frame_counter - self.last_sujood_frame > self.FRAME_GAP:
                        self.sujood_count += 1
                        self.last_sujood_frame = self.frame_counter

                    if self.sujood_count == 2 and self.rakat_count < 4:
                        self.rakat_count += 1
                        self.sujood_count = 0
                        self.status = f"Rakat {self.rakat_count}"

                    if self.detect_left_salam(landmarks) and self.rakat_count > 0:
                        self.status = f"Ended ({self.rakat_count} Rakats)"
                        self.started = False

            return {
                "rakat_count": self.rakat_count,
                "status": self.status,
                "sujood_count": self.sujood_count,
                "started": self.started
            }
        except Exception as e:
            return {
                "rakat_count": self.rakat_count,
                "status": f"Error: {str(e)}",
                "sujood_count": self.sujood_count,
                "started": self.started
            }

    def reset(self):
        self.rakat_count = 0
        self.started = False
        self.sujood_count = 0
        self.last_sujood_frame = 0
        self.status = "Raise hands for Takbeer..."
        self.frame_counter = 0