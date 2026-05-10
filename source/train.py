# modul do trenowania i ewaluacji systemu rozpoznawania twarzy :>

# dzialanie:
# - wczytanie zbiorow
#     * train (PROCESSED_AND_SPLIT/train)
#     * test w systemie (PROCESSED_AND_SPLIT/test)
#     * test spoza systemu (DIR_OTS)
# - wyznaczenie PCA
#     * srednia twarz
#     * eigenfaces
#     * zapis wynikow
# - rzutowanie danych na przestrzen PCA
# - trenowanie KNN na zbiorze treningowym
# - testowanie:
#     * accuracy, confusion matrix, classification report
#     * dodatkowo test na twarzach spoza systemu (czy model odrzuca)
# - zapis wynikow:
#     * obrazek sredniej twarzy
#     * zestaw eigenfaces
#     * raport tekstowy
# - zapis wytrenowanego modelu i mapowania etykiet

from sklearn.metrics import confusion_matrix, classification_report
from process_and_split import przetworz_jeden_obraz
from pathlib import Path
from tqdm import tqdm
import numpy as np
import cv2
import config
import pca
import model
import shutil

def wczytaj_zbior(folder: Path, tryb: str, name2id=None, slownik=None, start_id=0):
    # wczytaj zbior train/test
    # tryb "train" albo "test"
    
    obrazy, etykiety = [], []
    if name2id is None:
        name2id, slownik = {}, {}
    ID = start_id

    exts    = tuple(ext.lower() for ext in config.EXTS)
    pliki   = [p for p in folder.rglob("*") if p.suffix.lower() in exts]
    
    print(f"[INFO] znaleziono {len(pliki)} plikow w {folder}")

    for plik in tqdm(pliki, desc=f"wczytywanie {folder.name}"):
        
        if tryb == "train":
            osoba = plik.stem.split("_")[0]
            
        elif tryb == "test":
            osoba = plik.parent.name
            
        else:
            raise ValueError("tryb musi byc 'train' albo 'test'")

        if osoba not in name2id:
            name2id[osoba]  = ID
            slownik[ID]     = osoba
            ID             += 1

        etykieta    = name2id[osoba]
        img         = cv2.imread(str(plik), cv2.IMREAD_GRAYSCALE)
        if img is None:
            continue

        obrazy.append(img.flatten().astype(np.float32))
        etykiety.append(etykieta)

    if not obrazy:
        raise RuntimeError(f"brak obrazow w folderze {folder}")

    return (
        np.vstack(obrazy).astype(np.float32),
        np.array(etykiety, dtype=np.int32),
        name2id,
        slownik,
        ID,
    )

def wczytaj_ots(folder: Path):
    # wczytaj i przetworz osoby spoza systemu
    obrazy, etykiety    = [], []
    exts                = tuple(ext.lower() for ext in config.EXTS)
    pliki               = [p for p in folder.rglob("*") if p.suffix.lower() in exts]
    
    print(f"[INFO] znaleziono {len(pliki)} plikow OTS w {folder}")

    for plik in tqdm(pliki, desc="przetwarzanie OTS"):
        obraz = przetworz_jeden_obraz(plik)
        
        if obraz is None:
            continue
            
        obrazy.append(obraz.flatten().astype(np.float32))
        etykiety.append(-1)  # -1 = osoba spoza systemu

    if not obrazy:
        raise RuntimeError(f"brak poprawnych obrazow OTS w {folder}")

    return np.vstack(obrazy).astype(np.float32), np.array(etykiety, dtype=np.int32)

def zapisz_obraz(img_vec, shape, path):
    img = pca.obraz_1d_do_2d(img_vec, shape)
    cv2.imwrite(str(path), img)

def zapisz_eigenfaces(komponenty, shape, out_dir, ile=20):
    out_dir.mkdir(parents=True, exist_ok=True)
    
    for i in tqdm(range(min(ile, komponenty.shape[1])), desc="zapisywanie eigenfaces"):
        face        = komponenty[:, i]
        face_img    = (face - face.min()) / (face.max() - face.min() + 1e-8) * 255
        face_img    = pca.obraz_1d_do_2d(face_img, shape)
        cv2.imwrite(str(out_dir / f"eigenface_{i:02d}.png"), face_img)

def main():
    
    target1 = config.DIR_MODELS
    target2 = config.DIR_OUTPUT

    if target1.exists() or target2.exists():
        ans = input(f"Czysc foldery: \n{target1}\n{target2}\n(y/n): ").strip().lower()
        if ans == "y":
            if target1.exists():
                shutil.rmtree(target1)
            if target2.exists():
                shutil.rmtree(target2)
    
    config.DIR_MODELS.mkdir(parents=True, exist_ok=True)
    output_dir = Path(config.DIR_OUTPUT)
    output_dir.mkdir(parents=True, exist_ok=True)

    obrazy_train, etykiety_train, name2id, slownik, ID = wczytaj_zbior(
        config.DIR_PNS / "train", 
        "train"
    )
    
    obrazy_test, etykiety_test, name2id, slownik, ID = wczytaj_zbior(
        config.DIR_PNS / "test", 
        "test", 
        name2id, 
        slownik, 
        ID
    )

    # osoby z poza systemu trzeba przetworzyc
    obrazy_ots, etykiety_ots = wczytaj_ots(config.DIR_OTS)


    # PCA
    pca_info        = pca.wyznacz_pca(obrazy_train)
    komponenty      = pca_info["components"]
    srednia_twarz   = pca_info["srednia_twarz"]
    var_ratio       = pca_info["var_ratio"]
    cumsum_variance = pca_info["cumsum_variance"]


    np.save(config.DIR_MODELS / "komponenty.npy", komponenty)
    np.save(config.DIR_MODELS / "srednia_twarz.npy", srednia_twarz)


    zapisz_obraz(srednia_twarz, config.IMG_SHAPE, output_dir / "srednia_twarz.jpg")
    zapisz_eigenfaces(komponenty, config.IMG_SHAPE, output_dir / "eigenfaces")


    # rzutowanie
    Z_train     = pca.rzutuj(obrazy_train, srednia_twarz, komponenty)
    Z_test      = pca.rzutuj(obrazy_test, srednia_twarz, komponenty)
    Z_ots       = pca.rzutuj(obrazy_ots, srednia_twarz, komponenty)


    # KNN
    knn = model.FaceKNN().fit(Z_train, etykiety_train)
    model.zapisz_model(knn, config.DIR_MODELS / "knn.pkl", slownik)
    model.zapisz_etykiety(slownik, config.DIR_MODELS / "etykiety.json")


    # ewaluacja osob w systemi
    y_pred_test     = knn.predict(Z_test)
    accuracy        = np.mean(y_pred_test == etykiety_test)
    conf_matrix     = confusion_matrix(etykiety_test, y_pred_test)
    raport          = classification_report(
        etykiety_test,
        y_pred_test,
        target_names=[slownik[i] for i in sorted(set(etykiety_test))],
    )


    # ewaluacja osob z poza systemu
    y_pred_ots      = knn.predict_with_threshold(Z_ots, threshold=config.KNN_THRESHOLD)
    correct_ots     = np.sum(y_pred_ots == -1)
    ots_accuracy    = correct_ots / len(y_pred_ots)

    top = 10

    # raport
    with open(output_dir / "raport.txt", "w", encoding="utf-8") as f:
        f.write("=== PCA ===\n")
        f.write(f"liczba komponentow: {komponenty.shape[1]}\n")
        f.write(f"top {top} eigenvalues:\n{pca_info['eigenvalues'][:top]}\n\n")
        f.write(f"top {top} variance ratio:\n{var_ratio[:top]}\n\n")
        f.write(f"cumulative variance (pierwsze 20): {cumsum_variance[:20]}\n\n")
        
        f.write("=== KNN (osoby w systemie) ===\n")
        f.write(f"accuracy: {accuracy:.4f}\n\n")
        f.write("confusion matrix:\n")
        f.write(str(conf_matrix) + "\n\n")
        f.write("classification report:\n")
        f.write(" - precision: ile z rozpoznan tej osoby bylo poprawnych (TP / (TP+FP))\n")
        f.write(" - recall: ile zdjec tej osoby udalo sie poprawnie znalezc (TP / (TP+FN))\n")
        f.write(" - f1-score: srednia harmoniczna precision i recall\n")
        f.write(" - support: liczba zdjec tej osoby w zbiorze testowym\n\n")
        f.write(raport + "\n")
        
        f.write("=== KNN (osoby spoza systemu) ===\n")
        f.write(f"accuracy OTS: {ots_accuracy:.4f} ({correct_ots}/{len(y_pred_ots)})\n")

if __name__ == "__main__":
    main()
