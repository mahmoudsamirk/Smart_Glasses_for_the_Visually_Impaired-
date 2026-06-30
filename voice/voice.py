import whisper
import sounddevice as sd
import numpy as np
import string
import re
from difflib import SequenceMatcher


class VoiceCommand:

    def __init__(self):

        self.model = whisper.load_model("tiny")

        self.fs = 16000

        self.THRESHOLD = 0.6

        self.commands = {
            "انسان": "face",
            "اقرا": "ocr",
            "اشياء": "object",
            "فلوس": "money",
            "خروج": "exit"
        }

    def similarity(self, a, b):
        return SequenceMatcher(None, a, b).ratio()

    def normalize_arabic(self, text):

        text = re.sub("[إأآا]", "ا", text)
        text = re.sub("ى", "ي", text)
        text = re.sub("ؤ", "و", text)
        text = re.sub("ئ", "ي", text)
        text = re.sub("ة", "ه", text)

        text = re.sub(
            "[ًٌٍَُِّْـ]",
            "",
            text
        )

        text = re.sub(
            r"[a-zA-Z]",
            "",
            text
        )

        return text

    def listen(self):

        audio = sd.rec(
            int(5 * self.fs),
            samplerate=self.fs,
            channels=1,
            dtype="float32"
        )

        sd.wait()

        audio = np.squeeze(audio)

        result = self.model.transcribe(
            audio,
            fp16=False,
            language="ar"
        )

        text = result["text"].lower()

        text = text.translate(
            str.maketrans(
                "",
                "",
                string.punctuation
            )
        )

        text = text.strip()

        words = text.split()

        best_command = None
        best_score = 0

        for w in words:

            w_norm = self.normalize_arabic(w)

            for cmd in self.commands.keys():

                cmd_norm = self.normalize_arabic(cmd)

                score = self.similarity(
                    w_norm,
                    cmd_norm
                )

                if score > best_score:

                    best_score = score
                    best_command = cmd

        if best_score >= self.THRESHOLD:

            return self.commands[
                best_command
            ]

        return None