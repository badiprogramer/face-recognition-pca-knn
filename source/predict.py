# modul do predykcji na pojedynczych zdjeciach wrzucanych do DIR_PREDICT
# pokazuje oryginal, obraz po preprocessingu i rekonstrukcje z PCA
# wypisuje ladnie rozpoznanie (lub odrzucenie jesli poza systemem)

from process_and_split import przetworz_jeden_obraz
from collections import Counter
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
import cv2
import model
import pca
import config

def wczytaj_pca():
    komponenty = np.load(config.DIR_MODELS / "komponenty.npy")
    srednia_twarz = np.load(config.DIR_MODELS / "srednia_twarz.npy")
    return komponenty, srednia_twarz

def wypisz_wyniki(top: tuple, wyniki: dict, prog: float = 80.0):
    print("\n--- rezultat ---")
    if top[1] >= prog:
        print(f"Rozpoznano jako: \033[91m{top[0]}\033[0m\n")
    else:
        print("Rozpoznano: OSOBA SPOZA SYSTEMU\n")

    if wyniki:
        max_len = max(len(osoba) for osoba in wyniki)
        for osoba, procent in sorted(wyniki.items(), key=lambda x: -x[1]):
            print(f"{osoba:<{max_len}} : {procent:5.1f}%")

def main():
    # model + etykiety
    knn, slownik = model.wczytaj_model(config.DIR_MODELS / "knn.pkl")

    # pca
    komponenty, srednia_twarz = wczytaj_pca()

    # folder z osobami do predykcji
    folder_pred = Path(config.DIR_PREDICT)
    obrazy = [p for p in folder_pred.iterdir() if p.suffix.lower() in config.EXTS]

    if not obrazy:
        print("Brak obrazow lub zle rozszerzenie")
        return

    for plik in obrazy:
        print(f"[Plik] {plik.name}\n")

        oryginal = cv2.imread(str(plik))

        # preprocess
        ans = input(f"Czy zdjecie jest juz przetworzone?\n(y/else): ").strip().lower()
        if ans != 'y':
            processed = przetworz_jeden_obraz(plik)
            if processed is None:
                print(f"[YIKES] Brak twarzy na obrazie {plik.name}")
                exit()

        x = processed.flatten().astype(np.float32).reshape(1, -1)
        z = pca.rzutuj(x, srednia_twarz, komponenty)

        # rekonstrukcja twarzy po PCA
        recon = pca.odtworz(z, srednia_twarz, komponenty)
        recon = recon.reshape(processed.shape)

        # sasiedzi i procenty
        dystanse, indeksy   = knn.kneighbors(z, n_neighbors=config.KNN_NEIGHBORS)
        etykiety_sasiadow   = [knn.model._y[i] for i in indeksy[0]]
        licznik             = Counter(etykiety_sasiadow)
        total               = sum(licznik.values())
        wyniki              = {slownik[lab]: (cnt / total) * 100 for lab, cnt in licznik.items()} if total > 0 else {}

        if wyniki:
            top = max(wyniki.items(), key=lambda x: x[1])
        else:
            top = ("", 0.0)

        # konsola
        wypisz_wyniki(top, wyniki, prog=80.0)
        print("-" * 30)

        # wizualizacja
        fig, axs = plt.subplots(1, 3, figsize=(12, 4))
        axs[0].imshow(cv2.cvtColor(oryginal, cv2.COLOR_BGR2RGB))
        axs[0].set_title("Oryginal")
        axs[0].axis("off")

        axs[1].imshow(processed, cmap="gray")
        axs[1].set_title("Przetworzone")
        axs[1].axis("off")

        axs[2].imshow(recon, cmap="gray")
        axs[2].set_title("Rekonstrukcja PCA")
        axs[2].axis("off")

        if top[1] >= 80.0:
            fig = plt.gcf()
            # napis czarny
            fig.text(0.42, 0.92, "Rozpoznano jako:", fontsize=13, weight="bold", color="black")
            # imię na czerwono
            fig.text(0.58, 0.92, top[0], fontsize=13, weight="bold", color="red")
        else:
            plt.suptitle("Rozpoznano: OSOBA SPOZA SYSTEMU", fontsize=13, weight="bold")

        plt.tight_layout(rect=[0, 0.03, 1, 0.9])
        plt.show()

if __name__ == "__main__":
    main()