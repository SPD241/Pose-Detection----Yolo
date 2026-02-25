from ultralytics import YOLO
import cv2
import mediapipe as mp
from mediapipe.framework.formats import landmark_pb2
from mediapipe import solutions
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
import numpy as np

def Yolo():
    model = YOLO("yolo11n-pose.pt")

    cap = cv2.VideoCapture(0)

    while True:

        ret, frame = cap.read()

        if not ret:
            break

        results = model(source=frame, verbose = False)

        annotated_frame = results[0].plot()

        cv2.imshow("Despliegue de YOLO", annotated_frame)

        if cv2.waitKey(1) & 0xFF == ord('x'):
            break

    cap.release()
    cv2.destroyAllWindows()

class PoseEstimator:
    def __init__(self):
        self.pose = mp.solutions.pose.Pose()
        self.annotated_image = None

    def draw_landmarks(self, rgb_image, detection_result):
        pose_landmarks = detection_result.pose_landmarks
        self.annotated_image = np.copy(rgb_image)

        if pose_landmarks:
            pose_landmarks_proto = landmark_pb2.NormalizedLandmarkList()
            pose_landmarks_proto.landmark.extend([
                landmark_pb2.NormalizedLandmark(x=lmk.x, y=lmk.y, z=lmk.z)
                for lmk in pose_landmarks.landmark
            ])

            mp.solutions.drawing_utils.draw_landmarks(
                self.annotated_image,
                pose_landmarks_proto,
                mp.solutions.pose.POSE_CONNECTIONS,
                mp.solutions.drawing_styles.get_default_pose_landmarks_style()
            )

            height, width, _ = self.annotated_image.shape
            for idx, landmark in enumerate(pose_landmarks.landmark):
                x_px = int(landmark.x * width)
                y_px = int(landmark.y * height)
                cv2.putText(self.annotated_image, f'{idx}', (x_px, y_px),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 0), 1, cv2.LINE_AA)

        return self.annotated_image

    def process(self):
        cap = cv2.VideoCapture(0)

        while True:
            ret, frame = cap.read()
            if not ret:
                break

            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            results = self.pose.process(rgb_frame)

            annotated_image = self.draw_landmarks(rgb_frame, results)

            bgr_output = cv2.cvtColor(annotated_image, cv2.COLOR_RGB2BGR)
            cv2.imshow('Pose Detection', bgr_output)

            if cv2.waitKey(1) & 0xFF == ord('x'):
                break

        cap.release()
        cv2.destroyAllWindows()

if __name__ == "__main__":
    estimator = Yolo()


