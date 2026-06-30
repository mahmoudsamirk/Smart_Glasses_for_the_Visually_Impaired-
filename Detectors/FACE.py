import os
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'

import ssl
ssl._create_default_https_context = ssl._create_unverified_context

import cv2
import numpy as np
from keras_facenet import FaceNet
import time


class FaceRecognizer:

    def __init__(self, faces_folder="faces"):

        self.embedder = FaceNet()

        self.known_faces = self.load_known_faces(
            faces_folder
        )

        self.last_spoken = ""
        self.last_time = 0
        self.COOLDOWN = 3.0

    def normalize(self, v):
        return v / np.linalg.norm(v)

    def cosine(self, a, b):
        return np.dot(a, b) / (
            np.linalg.norm(a) *
            np.linalg.norm(b)
        )

    def load_known_faces(self, folder):

        known_faces = {}

        for person in os.listdir(folder):

            person_path = os.path.join(
                folder,
                person
            )

            if not os.path.isdir(person_path):
                continue

            embeddings = []

            for img_name in os.listdir(person_path):

                img_path = os.path.join(
                    person_path,
                    img_name
                )

                img = cv2.imread(img_path)

                if img is None:
                    continue

                rgb = cv2.cvtColor(
                    img,
                    cv2.COLOR_BGR2RGB
                )

                faces = self.embedder.extract(
                    rgb,
                    threshold=0.95
                )

                if len(faces) == 0:
                    continue

                emb = self.normalize(
                    faces[0]["embedding"]
                )

                embeddings.append(emb)

            if embeddings:
                known_faces[person] = embeddings

        return known_faces

    def recognize_faces(
        self,
        frame,
        threshold=0.75
    ):

        rgb = cv2.cvtColor(
            frame,
            cv2.COLOR_BGR2RGB
        )

        faces = self.embedder.extract(
            rgb,
            threshold=0.95
        )

        detected_names = []

        for face in faces:

            emb = self.normalize(
                face["embedding"]
            )

            best_score = -1
            best_name = "Unknown"

            for name, embs in self.known_faces.items():

                for ref_emb in embs:

                    score = self.cosine(
                        emb,
                        ref_emb
                    )

                    if score > best_score:

                        best_score = score
                        best_name = name

            if best_score > threshold:
                detected_names.append(best_name)
            else:
                detected_names.append("Unknown")

        return detected_names

    def should_speak(
        self,
        text,
        now
    ):

        if text == "":
            return False

        if text != self.last_spoken:

            self.last_spoken = text
            self.last_time = now

            return True

        if now - self.last_time >= self.COOLDOWN:

            self.last_time = now

            return True

        return False

    def build_message(self, names):

        names = [
            n for n in names
            if n != "Unknown"
        ]

        if not names:
            return "Unknown person"

        if len(names) == 1:
            return f"{names[0]} detected"

        return (
            " and ".join(names)
            + " detected"
        )

    def process(self, frame):

        now = time.time()

        names = self.recognize_faces(
            frame
        )

        message = None

        if names:

            msg = self.build_message(
                names
            )

            if self.should_speak(
                msg,
                now
            ):
                message = msg

        return {
            "frame": frame,
            "message": message,
            "detections": names
        }