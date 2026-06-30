import threading
from queue import Queue
import subprocess
import os
import time


class Speaker:

    def __init__(self):

        self.PIPER_PATH = r"C:\piper\piper.exe"

        self.EN_MODEL = r"C:\piper\en_US-lessac-medium.onnx"

        self.AR_MODEL = r"C:\piper\ar_JO-kareem-medium.onnx"

        self.tts_queue = Queue()

        threading.Thread(
            target=self.tts_worker,
            daemon=True
        ).start()

    def is_arabic(self, text):

        return any(
            '\u0600' <= c <= '\u06FF'
            for c in text
        )

    def run_piper(self, text):

        model = (
            self.AR_MODEL
            if self.is_arabic(text)
            else self.EN_MODEL
        )

        output_file = (
            f"output_{int(time.time())}.wav"
        )

        subprocess.run([
            self.PIPER_PATH,
            "--model",
            model,
            "--output_file",
            output_file
        ],
        input=text.encode("utf-8"))

        os.system(
            f'start "" "{output_file}"'
        )

    def tts_worker(self):

        while True:

            text = self.tts_queue.get()

            self.run_piper(text)

            time.sleep(1)

            self.tts_queue.task_done()

    def say(self, text):

        if text:
            self.tts_queue.put(text)