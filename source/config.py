# wszystkie parametry do pozostalych plikow

from pathlib import Path
import cv2

SEED = 12345

# Akceptowane rozszerzenia zdjec
EXTS = [".jpg", ".jpeg", ".png", ]


# Sciezki do folderow roboczych (mam takie windowsowe ze wzgledu na problem ze srodowiskiem)
DIR_RAW         = Path(r"C:\Users\kabad\Documents\University\sem4\biom\projekt\data\RAW")
DIR_PNS         = Path(r"C:\Users\kabad\Documents\University\sem4\biom\projekt\data\PROCESSED_AND_SPLIT")   # processed and split
DIR_OTS         = Path(r"C:\Users\kabad\Documents\University\sem4\biom\projekt\data\OUTSIDE_THE_SYSTEM")    # ludzie z poza systemu do testu
DIR_PREDICT     = Path(r"C:\Users\kabad\Documents\University\sem4\biom\projekt\data\PREDICT")
DIR_MODELS      = Path(r"C:\Users\kabad\Documents\University\sem4\biom\projekt\models")
DIR_OUTPUT      = Path(r"C:\Users\kabad\Documents\University\sem4\biom\projekt\output")


# Process and split
H_AND_W         = 100       # wycinki twarzy skalowane do 100x100 | HEIGHT_AND_WIDTH   
IMG_SHAPE       = (H_AND_W, H_AND_W)
USE_CLAHE       = False

# Detekcja twarz
HAAR_FACE           = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
HAAR_EYE            = cv2.data.haarcascades + "haarcascade_eye.xml"
SCALE_FACTOR        = 1.1       # im wieksze, tym szybsze, ale mniej dokladne wykrywanie
HAAR_MIN_NEIGHBORS  = 4         # ile detekcji by zaakceptowac obiekt

# Split
MIN_TEST        = 3         # ile zdjec MUSI byc w zbiorze \test
MIN_TRAIN       = 10        # za malo = underfitting
MAX_TRAIN       = 20        # za duzo = overfitting


# PCA
PCA_COMPONENTS     = 50     # docelowa liczba wymiarow po redukcji
VARIANCE_TARGET    = 0.90   # ile wariancji zachowac (jesli USE_VARIANCE = True)
USE_VARIANCE       = True


# Klasyfikacja
KNN_THRESHOLD      = 0.65           # prog odrzucenia z systemu
KNN_NEIGHBORS      = 10
METRIC             = "euclidean"    # "euclidean" lub "cosine"
KNN_WEIGHTS        = "distance"     # "uniform"(kazdy tak samo wazny) lub "distance"(blizsi = wazniejsi)
