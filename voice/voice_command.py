from difflib import SequenceMatcher
import sounddevice as sd
import string
import numpy as np
import whisper


class VoiceCommand:

    def __init__(self):

        self.model = whisper.load_model("tiny")

        self.fs = 16000
        self.THRESHOLD = 0.6

        self.commands = [
            "face",
            "read",
            "object",
            "money"
        ]

    def similarity(self, a, b):
        return SequenceMatcher(None, a, b).ratio()

    def listen(self):

        audio = sd.rec(
            int(2 * self.fs),
            samplerate=self.fs,
            channels=1,
            dtype="float32"
        )

        sd.wait()

        audio = np.squeeze(audio)

        result = self.model.transcribe(
            audio,
            fp16=False
        )

        text = result["text"].lower()

        text = text.translate(
            str.maketrans("", "", string.punctuation)
        )

        print(f"Recognized: {text}")

        words = text.split()

        best_command = None
        best_score = 0

        for w in words:

            for cmd in self.commands:

                score = self.similarity(w, cmd)

                if score > best_score:

                    best_score = score
                    best_command = cmd

        if best_score >= self.THRESHOLD:
            print(
                f"Command={best_command} "
                f"Score={best_score:.2f}"
            )

            return best_command

        return None