import ssl
ssl._create_default_https_context = ssl._create_unverified_context

import cv2
import easyocr
import time


class OCRReader:

    def __init__(self):

        self.reader = easyocr.Reader(
            ['ar', 'en'],
            gpu=False
        )

        self.last_spoken_text = ""
        self.last_time = 0
        self.INTERVAL = 2.0

    def preprocess_frame(self, frame):

        gray = cv2.cvtColor(
            frame,
            cv2.COLOR_BGR2GRAY
        )

        return gray

    def run_ocr(self, img):

        result = self.reader.readtext(
            img,
            detail=1,
            paragraph=False
        )

        words = []

        for box, text, conf in result:

            if conf < 0.35:
                continue

            words.append(text)

        return words

    def should_speak(self, text, now):

        if text == "":
            return False

        if text != self.last_spoken_text:

            self.last_spoken_text = text
            self.last_time = now

            return True

        if now - self.last_time >= self.INTERVAL:

            self.last_time = now

            return True

        return False

    def process(self, frame):

        processed = self.preprocess_frame(
            frame
        )

        now = time.time()

        words = self.run_ocr(
            processed
        )

        message = None

        if words:

            text = " ".join(words)

            if self.should_speak(
                text,
                now
            ):
                message = text

        return {
            "frame": frame,
            "message": message,
            "detections": words
        }