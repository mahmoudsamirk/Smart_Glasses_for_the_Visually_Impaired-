import cv2
import threading
import time
from Detectors.object import ObjectDetector
from Detectors.MONEY import MoneyDetector
from Detectors.FACE import FaceRecognizer
from Detectors.OCR import OCRReader

from voice.voice_command import VoiceCommand
from voice.TTS import Speaker


class SystemManager:

    def __init__(self):

        # ================= CAMERA =================
        self.cap = cv2.VideoCapture(0)

        if not self.cap.isOpened():
            raise RuntimeError("Cannot open camera")

        # ================= MODES =================
        self.current_mode = "object"   # DEFAULT MODE
        self.running = True

        # ================= DETECTORS =================
        self.object_detector = ObjectDetector()
        self.money_detector = MoneyDetector()
        self.face_recognizer = FaceRecognizer()
        self.ocr_reader = OCRReader()

        # ================= VOICE =================
        self.voice_command = VoiceCommand()
        self.speaker = Speaker()

        # ================= STARTUP =================
        self.speaker.say("Object Detection Mode")
        self.last_message = ""
        self.last_message_time = 0
        self.MESSAGE_COOLDOWN = 3

    # =====================================================
    # Voice Thread
    # =====================================================

    def voice_listener(self):

        while self.running:

            try:

                command = self.voice_command.listen()

                if command is None:
                    continue

                if command == "face":

                    self.current_mode = "face"

                    print("FACE MODE")

                    self.speaker.say(
                        "Face Recognition Mode"
                    )

                elif command == "ocr" or command == "read":

                    self.current_mode = "ocr"

                    print("OCR MODE")

                    self.speaker.say(
                        "Reading Mode"
                    )

                elif command == "money":

                    self.current_mode = "money"

                    print("MONEY MODE")

                    self.speaker.say(
                        "Money Detection Mode"
                    )

                elif command == "object":

                    self.current_mode = "object"

                    print("OBJECT MODE")

                    self.speaker.say(
                        "Object Detection Mode"
                    )

                elif command == "exit":

                    self.running = False

            except Exception as e:

                print(
                    f"Voice Error: {e}"
                )

    # =====================================================
    # Main Loop
    # =====================================================

    def run(self):

        voice_thread = threading.Thread(
            target=self.voice_listener,
            daemon=True
        )

        voice_thread.start()

        while self.running:

            ret, frame = self.cap.read()

            if not ret:
                continue

            result = None

            # ================= OBJECT =================
            if self.current_mode == "object":

                result = self.object_detector.process(
                    frame
                )

            # ================= MONEY =================
            elif self.current_mode == "money":

                result = self.money_detector.process(
                    frame
                )

            # ================= FACE =================
            elif self.current_mode == "face":

                result = self.face_recognizer.process(
                    frame
                )

            # ================= OCR =================
            elif self.current_mode == "ocr":

                result = self.ocr_reader.process(
                    frame
                )

            if result:

                frame = result["frame"]

                message = result["message"]

                if message:

                    now = time.time()

                    if (
                            message != self.last_message
                            or
                            now - self.last_message_time >= self.MESSAGE_COOLDOWN
                    ):
                        print(message)

                        self.speaker.say(message)

                        self.last_message = message
                        self.last_message_time = now

            cv2.putText(
                frame,
                f"Mode: {self.current_mode}",
                (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX,
                1,
                (0, 255, 0),
                2
            )

            cv2.imshow(
                "Smart Glasses",
                frame
            )

            key = cv2.waitKey(1)

            if key == 27:
                break

        self.shutdown()

    # =====================================================
    # Shutdown
    # =====================================================

    def shutdown(self):

        self.running = False

        self.cap.release()

        cv2.destroyAllWindows()

        print("System Stopped")


if __name__ == "__main__":

    system = SystemManager()

    system.run()