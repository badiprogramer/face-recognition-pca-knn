# modul do przetwarzania zdjec pod PCA oraz podzialu zbioru na \train \test \test_not_processed
# kod dosc obszerny, bo musi obsluzyc rozne bledy

# zasada dzialania:
#   - dla kazdej osoby bierzemy wszystkie zdjecia z katalogu RAW
#   - mieszamy je losowo
#   - nastepnie probujemy podzielic (jesli sie da):
#       * do \train trafia co najmniej MIN_TRAIN poprawnie przetworzonych zdjec
#       * do \test trafia co najmniej MIN_TEST poprawnie przetworzonych zdjec (z podzialem na imienne foldery)
#       * jesli sa nadwyzki, dorzucamy kolejne zdjecia do \train az do MAX_TRAIN
#       * cala reszta zdjec do \test_not_processed (z podzialem na imienne foldery)
#   - jezeli nie udalo sie osiagnac minimalnych progow (np. za malo twarzy) -> cala osoba idzie na skip

# przetwarzanie zdjec = przygotowanie pod PCA
# PCA dziala na roznicach wartosci pikseli i zaklada obrazy w skali szarosci
# dlatego preprocessing obejmuje:
#   - konwersje do skali szarosci
#   - detekcje najwiekszej twarzy w obrazie
#   - probe wykrycia oczu
#       * jezeli wykryte -> wykonujemy transformacje afiniczna, zeby oczy byly zawsze w tym samym miejscu
#   - normalizacje obszaru do 100x100 px
#   - (opcjonalnie) CLAHE do poprawy kontrastu

# zasady odrzucania:
#   - brak twarzy -> odrzucamy zdjecie
#   - brak oczu -> zapisujemy twarz bez wyrownania
#   - zbyt malo zdjec w sumie -> skip calej osoby

# foldery wynikowe:
#   PROCESSED_AND_SPLIT\train               – wszystkie zdjecia treningowe wrzucane razem
#   PROCESSED_AND_SPLIT\test\<osoba>        – zdjecia testowe, kazdy ma osobny folder
#   PREDICT\in_system_not_processed\<osoba> – pozostale zdjecia, ktore juz nie byly potrzebne

# do wykrywania twarzy i oczu korzystamy z Haar Cascade
# zdjecia byly robione w kontrolowanych warunkach, wiec mozna bylo ustawic dosc wysokie progi min. wielkosci

# glowna funkcja: przetworz_jeden_obraz(path)
#   zwraca twarz 100x100 jako ndarray (albo None jesli nie udalo sie znalezc twarzy)
#   uzywana tez do predykcji pojedynczych zdjec

from pathlib import Path
from tqdm import tqdm  # do wyswietlania pasku postepu
import numpy as np
import cv2
import config
import shutil
import random

_face_cascade = cv2.CascadeClassifier(config.HAAR_FACE)
_eye_cascade = cv2.CascadeClassifier(config.HAAR_EYE)

def clahe(img):
    if not config.USE_CLAHE:
        return img
        
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(10, 10))
    return clahe.apply(img)

def make_gray(img):
    return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

def znajdz_najwieksza_twarz(img: np.ndarray, min_face_dim):
    twarze = _face_cascade.detectMultiScale(
        img, 
        scaleFactor=config.SCALE_FACTOR, 
        minNeighbors=config.HAAR_MIN_NEIGHBORS, 
        minSize=min_face_dim,
    )
    
    if len(twarze) == 0:
        return None
        
    return max(twarze, key=lambda b: b[2] * b[3]) # o najwiekszej powierzchni

def czesc_wspolna(a, b):
    # oblicza czesc wspolna dwoch prostokatow
    # a, b = (x, y, w, h)
    
    ax1, ay1 = a[0], a[1]                  # lewy górny
    ax2, ay2 = a[0] + a[2], a[1] + a[3]    # prawy dolny
    bx1, by1 = b[0], b[1]                  # lewy górny
    bx2, by2 = b[0] + b[2], b[1] + b[3]    # prawy dolny
    
    inter_x1, inter_y1 = max(ax1, bx1), max(ay1, by1)
    inter_x2, inter_y2 = min(ax2, bx2), min(ay2, by2)

    if inter_x1 < inter_x2 and inter_y1 < inter_y2:
        return (inter_x2 - inter_x1) * (inter_y2 - inter_y1)
        
    return 0

def znajdz_oczy(img, twarz, min_eyes_dim):
    if twarz is None:
        return []

    x, y, w, h = twarz
    roi = img[y:y + h, x:x + w] # region of interest

    oczy = _eye_cascade.detectMultiScale(
        roi,
        scaleFactor=config.SCALE_FACTOR,
        minNeighbors=config.HAAR_MIN_NEIGHBORS,
        minSize=min_eyes_dim
    )

    if len(oczy) < 2:
        return []

    # sortowanie od najwiekszego
    oczy = sorted(oczy, key=lambda b: b[2] * b[3], reverse=True)

    for i in range(len(oczy)):
        for j in range(i+1, len(oczy)):
            e1, e2 = oczy[i], oczy[j]

            # wyrzucam pary oczu, jeżeli mają więcej niż 10% wspólnej powierzchni
            # czasem wykrywane jest to samo oko kilkukrotnie
            inter = czesc_wspolna(e1, e2)
            min_area = min(e1[2]*e1[3], e2[2]*e2[3])
            if inter > 0.1 * min_area:
                continue

            # środki oczu
            c1x, c1y = x + e1[0] + e1[2]/2, y + e1[1] + e1[3]/2
            c2x, c2y = x + e2[0] + e2[2]/2, y + e2[1] + e2[3]/2

            # żeby nie były jeden nad drugim
            if abs(c1y - c2y) > 0.25 * h:
                continue

            # dobre pary
            if c1x < c2x:
                return [(c1x, c1y), (c2x, c2y)]
            else:
                return [(c2x, c2y), (c1x, c1y)]

    return []

def wyrownaj_po_oczach(img, twarz, min_eyes_dim):
    if twarz is None:
        return None

    oczy = znajdz_oczy(img, twarz, min_eyes_dim)
    if len(oczy) < 2:
        x, y, w, h = twarz
        return cv2.resize(
            img[y:y+h, x:x+w], 
            config.IMG_SHAPE, 
            interpolation=cv2.INTER_AREA
        )

    (lx, ly), (px, py) = oczy
    OUT_H, OUT_W = config.IMG_SHAPE

    # docelowe polozenie oczu w obrazie 100x100
    cel_lewe  = (0.30 * OUT_W, 0.40 * OUT_H)
    cel_prawe = (0.70 * OUT_W, 0.40 * OUT_H)

    poz_oczy = np.float32([
        [lx, ly],
        [px, py],
        [(lx + px) / 2.0, (ly + py) / 2.0 + (px - lx) / 2.0]
    ])

    cel_oczy = np.float32([
        cel_lewe,
        cel_prawe,
        [(cel_lewe[0] + cel_prawe[0]) / 2.0, cel_lewe[1] + (cel_prawe[0] - cel_lewe[0]) / 2.0]
    ])

    # afiniczna transformacja obrazu by oczy znalazly sie w okreslonych miejscach
    M = cv2.getAffineTransform(poz_oczy, cel_oczy)
    rezultat = cv2.warpAffine(
        img, 
        M, 
        (OUT_W, OUT_H), 
        flags=cv2.INTER_LINEAR, 
        borderMode=cv2.BORDER_REPLICATE
    )

    return rezultat

def przetworz_jeden_obraz(path, set_eyes_and_face_min=False, min_face_dim=(500, 500), min_eyes_dim=(200,200)):
    img = cv2.imread(str(path))
    if img is None:
        return None

    grey = make_gray(img)
    h, w = grey.shape
    
    face_rect = None

    if set_eyes_and_face_min:
        face_rect = znajdz_najwieksza_twarz(grey, min_face_dim)
        
    else:
        for scale in [(0.5, 0.5), (0.3, 0.3), (0.1, 0.1)]:
            min_face_dim = (int(w * scale[0]), int(h * scale[1]))
            
            min_eyes_dim = (
                int(min_face_dim[0] * 0.1),
                int(min_face_dim[1] * 0.1)
            )
            face_rect = znajdz_najwieksza_twarz(grey, min_face_dim)
            if face_rect is not None:
                break
    
    if face_rect is None:
        return None

    # proba wyrownania oczu
    rezultat = wyrownaj_po_oczach(grey, face_rect, min_eyes_dim)

    # poprawa kontrastu (opcjonalne)
    rezultat = clahe(rezultat)

    # skalowanie do 100x100
    twarz = cv2.resize(
        rezultat, 
        config.IMG_SHAPE, 
        interpolation=cv2.INTER_AREA
    )

    return twarz

def obrob_folder(wej: Path, wyj: Path, czysc=True):
    if czysc:
        target1 = wyj
        target2 = config.DIR_PREDICT / "in_system_not_processed"

        if target1.exists() or target2.exists():
            ans = input(f"Czysc foldery: \n{target1}\n{target2}\n(y/n): ").strip().lower()
            if ans == "y":
                if target1.exists():
                    shutil.rmtree(target1)
                if target2.exists():
                    shutil.rmtree(target2)
    print("")
    
    # sciezki wyjsciowe
    out_train_proc  = wyj / "train"
    out_test_proc   = wyj / "test"
    out_test_unproc = config.DIR_PREDICT / "in_system_not_processed"

    out_train_proc.mkdir(parents=True, exist_ok=True)
    out_test_proc.mkdir(parents=True, exist_ok=True)
    out_test_unproc.mkdir(parents=True, exist_ok=True)

    # statystyki
    staty = {
        "zle rozszerzenie": 0,
        "brak twarzy": 0,
        "ok": 0,
        "skip osob": 0
    }
    zdjecia_bez_twarzy = []
    skip_osob = []

    MIN_TRAIN             = config.MIN_TRAIN
    MIN_TEST              = config.MIN_TEST
    MAX_TRAIN             = config.MAX_TRAIN
    MIN_IMAGES_PER_PERSON = MIN_TRAIN + MIN_TEST

    def _valid(p: Path) -> bool:
        return p.is_file() and p.suffix.lower() in config.EXTS

    ludzie = [p for p in wej.iterdir() if p.is_dir()]
    total_people = len(ludzie)
    i=0
    print(f"Do przetworzenia {total_people} osob:")

    #
    for osoba in wej.iterdir():
        i += 1
        if not osoba.is_dir():
            continue

        imgs = [z for z in osoba.iterdir() if _valid(z)]
        if len(imgs) < MIN_IMAGES_PER_PERSON:
            staty["skip osob"] += 1
            skip_osob.append(osoba.name)
            continue

        random.shuffle(imgs)

        osoba_train, osoba_test, pozostale = [], [], []

        total_imgs = len(imgs)

        with tqdm(total=total_imgs, desc=f"{i}) {osoba.name}", unit="img") as pbar:
            for idx, img in enumerate(imgs):
                obraz = przetworz_jeden_obraz(img)
                if obraz is None:
                    staty["brak twarzy"] += 1
                    zdjecia_bez_twarzy.append(f"{osoba.name}/{img.name}")
                else:
                    if len(osoba_train) < MIN_TRAIN:
                        osoba_train.append((img.name, obraz))
                    elif len(osoba_test) < MIN_TEST:
                        osoba_test.append((img.name, obraz))
                    elif len(osoba_train) < MAX_TRAIN:
                        osoba_train.append((img.name, obraz))
                    else:
                        pozostale.extend(imgs[idx:])
                        pbar.update(total_imgs - idx)
                        break
                pbar.update(1)

        # czy wystarczajaco zdjec
        if len(osoba_train) < MIN_TRAIN or len(osoba_test) < MIN_TEST:
            staty["skip osob"] += 1
            skip_osob.append(osoba.name)
            continue

        # ~ zapisywanie
        # train
        for name, obraz in osoba_train:
            cv2.imwrite(str(out_train_proc / f"{osoba.name}_{name}"), obraz)
            staty["ok"] += 1

        # test
        out_proc_osoba = out_test_proc / osoba.name
        out_proc_osoba.mkdir(parents=True, exist_ok=True)
        for name, obraz in osoba_test:
            cv2.imwrite(str(out_proc_osoba / name), obraz)
            staty["ok"] += 1

        # nieprzetworzone
        if not pozostale:
            out_unproc_osoba = out_test_unproc / f"{osoba.name} - puste"
        else:
            out_unproc_osoba = out_test_unproc / osoba.name
        out_unproc_osoba.mkdir(parents=True, exist_ok=True)
        for img in pozostale:
            shutil.copy2(img, out_unproc_osoba / img.name)

    # raport
    print("\n-- RAPORT --\n")
    print(f"Poprawnie zapisanych zdjec : {staty['ok']}")
    print(f"Pominietych osob           : {staty['skip osob']}")
    print(f"Zdjec bez twarzy           : {staty['brak twarzy']}")
    print(f"Zlych rozszerzen           : {staty['zle rozszerzenie']}")

    if zdjecia_bez_twarzy:
        print("\nZdjecia bez twarzy:")
        for yikes in zdjecia_bez_twarzy:
            print(f"  - {yikes}")

    if skip_osob:
        print("\nPominiete osoby:")
        for s in skip_osob:
            print(f"  - {s}")

def main():
    obrob_folder(Path(config.DIR_RAW), Path(config.DIR_PNS), czysc=True)
    
if __name__ == "__main__":
    main()