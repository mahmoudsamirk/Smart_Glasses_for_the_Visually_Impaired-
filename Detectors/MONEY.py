# Detectors/MONEY.py

from ultralytics import YOLO


class MoneyDetector:

    def __init__(self):
        self.model = YOLO("best.pt")

    def get_currency_name(self, class_name):

        match class_name:
            case "0" | "11" | "12" | "10Egp":
                return "10 Pounds"

            case "1" | "2" | "5Egp":
                return "5 Pounds"

            case "3" | "7" | "13" | "20Egp":
                return "20 Pounds"

            case "10" | "6" | "50Egp":
                return "50 Pounds"

            case "9" | "100Egp":
                return "100 Pounds"

            case "4" | "5" | "200Egp":
                return "200 Pounds"

            case _:
                return None

    def process(self, frame):

        results = self.model(
            frame,
            conf=0.7,
            verbose=False
        )

        detected = []

        for r in results:

            for box in r.boxes:

                cls_id = int(box.cls[0])

                class_name = self.model.names[cls_id]

                readable = self.get_currency_name(
                    class_name
                )

                if readable:
                    detected.append(readable)

        message = None

        if detected:
            message = ", ".join(set(detected))

        return {
            "frame": frame,
            "message": message,
            "detections": detected
        }