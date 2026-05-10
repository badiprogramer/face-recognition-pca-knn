# modul implementujacy analize PCA (Principal Component Analysis)
# dla zdjec twarzy (metoda eigenfaces)

# co robi:
#   - zamienia obrazy 2D (100x100) na 1D (wektor 10,000 elementow)
#   - wyznacza srednia twarz (uśredniony obraz wszystkich osob)
#   - oblicza eigenfaces (wektory wlasne = kierunki najwiekszych roznic miedzy twarzami)
#   - dobiera liczbe komponentow (albo sztywno, albo wg pokrycia wariancji, np. 90%)
#   - rzutuje twarze na przestrzen PCA (redukcja wymiarow)
#   - pozwala tez odtworzyc twarz z przestrzeni PCA (rekonstrukcja przyblizona)

import numpy as np
import config

def splaszcz(img):
    # 100*100 -> 1*10,000
    X = np.asarray(img)
    return X.reshape((X.shape[0], -1)).astype(np.float32)

def wyznacz_srednia_twarz(X):
    # srednia wzdluz kolum czyli tez zwraca 1*10,000
    return np.mean(X, axis=0, dtype=np.float32)

def obraz_1d_do_2d(vec, shape):
    # wektor 1D z powrotem do obrazka
    return vec.reshape(shape)

def wyznacz_pca(X):
    variance_target = config.VARIANCE_TARGET
    
    # centrowanie wzgledem sredniej
    srednia_twarz = wyznacz_srednia_twarz(X)
    Xc = X - srednia_twarz

    # macierz kowariancji
    cov_matrix = np.dot(Xc, Xc.T)

    # wartosci i wektory wlasne, posortowane od najmocniejszych
    # wektory wlasne - kierunki zmian
    # wartosci wlasne - im wieksza tym wieksza zmiana w tym kierunku
    wartosci, wektory = np.linalg.eigh(cov_matrix)
    idx = np.argsort(-wartosci)
    wartosci = wartosci[idx]
    wektory = wektory[:, idx]

    # wracamy do oryginalych wymiarow
    eigenfaces = np.dot(Xc.T, wektory)

    # normalizacja wektorow
    normy = np.linalg.norm(eigenfaces, axis=0) + 1e-8
    eigenfaces = eigenfaces / normy

    # dobierz liczbe komponentow
    # wiecej komponentow => lepiej odwzorowane dane, ale wyzszy wymiar
    if config.USE_VARIANCE:
        total = np.sum(wartosci)
        cumsum = np.cumsum(wartosci) / (total + 1e-8)
        number_of_components = int(np.searchsorted(cumsum, variance_target) + 1)
    else:
        cumsum = np.cumsum(wartosci) / (np.sum(wartosci) + 1e-8)
        number_of_components = config.PCA_COMPONENTS


    # komponenty to eigenfaces, ktore zostawiamy (te istotne)
    komponenty = eigenfaces[:, :number_of_components].astype(np.float32)

    # info o wariancji
    var = wartosci[:number_of_components].astype(np.float32)
    var_ratio = var / (np.sum(wartosci) + 1e-8)

    return {
        "components": komponenty,
        "srednia_twarz": srednia_twarz,
        "var_ratio": var_ratio,        
        "eigenvalues": wartosci,
        "cumsum_variance": cumsum
    }

def rzutuj(X, srednia_twarz, komponenty):
    # rzutowanie twarzy na przestrzen eigenfaces, czyli redukcja wymiarow
    Xc = X - srednia_twarz
    return np.dot(Xc, komponenty)

def odtworz(proj, srednia_twarz, komponenty):
    # bierze wspolrzedne twarzy w PCA i odtwarza przyblizone oryginalne zdjecie
    return srednia_twarz + np.dot(proj, komponenty.T)
