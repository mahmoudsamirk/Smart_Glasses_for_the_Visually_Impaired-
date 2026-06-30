from ultralytics import YOLO
from collections import deque
import cv2
import time


class ObjectDetector:

    def __init__(self, model_path="models/yolov8n.pt"):

        self.model = YOLO(model_path)

        self.CONF_THRESHOLD = 0.3
        self.SMOOTH_WINDOW = 3
        self.RESET_THRESHOLD = 80

        self.pixel_history = {}
        self.current_bucket = {}

        self.last_message = ""
        self.last_message_time = 0

    def get_direction(self, cx, frame_width):

        if cx < frame_width * 0.33:
            return "left"

        elif cx > frame_width * 0.66:
            return "right"

        return "front"

    def base_bucket(self, pixel_h, label):

        if label == "person":

            if pixel_h >= 470:
                return "very close", "danger"

            elif pixel_h >= 390:
                return "around 1 meter", "warning"

            elif pixel_h >= 210:
                return "around 2 meters", "warning"

            elif pixel_h >= 130:
                return "around 3 meters", "safe"

            else:
                return "far", "safe"

        elif label == "chair":

            if pixel_h >= 300:
                return "very close", "danger"

            elif pixel_h >= 220:
                return "around 1 meter", "warning"

            elif pixel_h >= 140:
                return "around 2 meters", "warning"

            elif pixel_h >= 90:
                return "around 3 meters", "safe"

            else:
                return "far", "safe"

        else:

            if pixel_h >= 300:
                return "very close", "danger"

            elif pixel_h >= 150:
                return "close", "warning"

            else:
                return "far", "safe"

    def build_message(self, obj):

        label = obj["label"]
        distance = obj["distance_text"]
        direction = obj["direction"]
        level = obj["level"]

        if level == "danger":
            prefix = "Danger"

        elif level == "warning":
            prefix = "Warning"

        else:
            prefix = "Safe"

        return f"{prefix}: {label} {distance} on the {direction}"

    def process(self, frame):

        frame_width = frame.shape[1]

        results = self.model(frame, verbose=False)[0]

        detected = []

        for box in results.boxes:

            conf = float(box.conf[0])

            if conf < self.CONF_THRESHOLD:
                continue

            x1, y1, x2, y2 = map(int, box.xyxy[0])

            label = self.model.names[int(box.cls[0])]

            pixel_h = y2 - y1

            if pixel_h <= 0:
                continue

            if label not in self.pixel_history:
                self.pixel_history[label] = deque(
                    maxlen=self.SMOOTH_WINDOW
                )

            self.pixel_history[label].append(pixel_h)

            smooth_h = int(
                sum(self.pixel_history[label])
                / len(self.pixel_history[label])
            )

            distance_text, level = self.base_bucket(
                smooth_h,
                label
            )

            cx = (x1 + x2) // 2

            direction = self.get_direction(
                cx,
                frame_width
            )

            color = (
                (0, 0, 255)
                if level == "danger"
                else (0, 255, 255)
                if level == "warning"
                else (0, 255, 0)
            )

            cv2.rectangle(
                frame,
                (x1, y1),
                (x2, y2),
                color,
                2
            )

            cv2.putText(
                frame,
                f"{label} {distance_text}",
                (x1, max(20, y1 - 10)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                color,
                2
            )

            detected.append({
                "label": label,
                "distance_text": distance_text,
                "direction": direction,
                "level": level,
                "smooth_h": smooth_h
            })

        detected.sort(
            key=lambda x: -x["smooth_h"]
        )

        message = None

        if detected:

            nearest = detected[0]

            message = self.build_message(
                nearest
            )

        return {
            "frame": frame,
            "message": message,
            "detections": detected
        }