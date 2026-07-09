import os
import librosa
import numpy as np
import pandas as pd

DATASET_PATH = "dataset"

emotion_labels = {
    "01": "neutral",
    "02": "calm",
    "03": "happy",
    "04": "sad",
    "05": "angry",
    "06": "fearful",
    "07": "disgust",
    "08": "surprised"
}


def extract_features(file_path):
    audio, sample_rate = librosa.load(file_path)

    mfcc = librosa.feature.mfcc(
        y=audio,
        sr=sample_rate,
        n_mfcc=40
    )

    return np.mean(mfcc.T, axis=0)


features = []
labels = []


for actor in os.listdir(DATASET_PATH):

    actor_path = os.path.join(DATASET_PATH, actor)

    if os.path.isdir(actor_path):

        for file in os.listdir(actor_path):

            if file.endswith(".wav"):

                file_path = os.path.join(actor_path, file)

                emotion_code = file.split("-")[2]

                feature = extract_features(file_path)

                features.append(feature)
                labels.append(emotion_labels[emotion_code])


df = pd.DataFrame(features)
df["emotion"] = labels

df.to_csv("features.csv", index=False)

print("Feature extraction completed!")
print("Files processed:", len(features))