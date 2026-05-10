# modul klasyfikatora twarzy oparty na KNN
# prosty wrapper wokol sklearn.KNeighborsClassifier

# co robi:
#   - trzyma model KNN
#   - udostepnia metody fit/predict/score tak jak sklearn
#   - dodaje predict_with_threshold => pozwala odrzucac osoby spoza systemu
#   - ma tez funkcje pomocnicze do zapisu/wczytywania modelu i etykiet

from sklearn.neighbors import KNeighborsClassifier
from pathlib import Path
import numpy as np
import joblib
import json
import config

class FaceKNN:
    def __init__(self):
        self.model = KNeighborsClassifier(
            n_neighbors=config.KNN_NEIGHBORS,
            metric=config.METRIC,
            weights=config.KNN_WEIGHTS
        )
        self.classes_ = None

    def fit(self, obrazy, etykiety):
        self.model.fit(obrazy, etykiety)
        self.classes_ = self.model.classes_
        return self

    def predict(self, obrazy):
        return self.model.predict(obrazy)

    def predict_probability(self, obrazy):
        return self.model.predict_proba(obrazy)

    def kneighbors(self, obrazy, n_neighbors=None, return_distance=True):
        return self.model.kneighbors(
            obrazy,
            n_neighbors=n_neighbors,
            return_distance=return_distance
        )

    def score(self, obrazy, etykiety):
        return self.model.score(obrazy, etykiety)

    def predict_with_threshold(self, obrazy, threshold=None):
        if threshold is None:
            threshold = config.KNN_THRESHOLD

        distances, indices = self.kneighbors(
            obrazy,
            n_neighbors=self.model.n_neighbors,
            return_distance=True
        )
        preds = self.model.predict(obrazy)

        wyniki = []
        for dist, pred in zip(distances, preds):
            if dist[0] > threshold:
                wyniki.append(-1)   # -1 = osoba spoza systemu
            else:
                wyniki.append(pred)

        return np.array(wyniki)

def zapisz_model(model: FaceKNN, path: str, labels: dict = None):
    # zapisuje tez etykiety jak widac
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    ksiazka = {"model": model, "labels": labels}
    joblib.dump(ksiazka, path)

def wczytaj_model(path: str):
    data = joblib.load(path)
    return data["model"], data.get("labels")

def zapisz_etykiety(mapping: dict, path: str):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(mapping, f, ensure_ascii=False, indent=2)

def wczytaj_etykiety(path: str) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    return {int(k): v for k, v in data.items()}
