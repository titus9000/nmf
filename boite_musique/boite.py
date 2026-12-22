"""Apprentissage des lamelles d'une boite a musique par IS-NMF basse resolution.

Outils communs : representation temps-frequence, IS-NMF, statistique KS.
"""
import librosa
import numpy as np
from scipy import stats

MIDI_MIN = 68  # sol#4 (415 Hz) ; 32 demi-tons -> re#7 (2489 Hz)
F_BANDES = 32
N_FFT = 8192
HOP = 1024
EPS = 1e-10


def spectrogramme(chemin, n_fft=N_FFT, hop=HOP):
    """Spectrogramme de puissance |STFT|^2, frequences, frequence d'echantillonnage."""
    y, sr = librosa.load(chemin, sr=None, mono=True)
    S = np.abs(librosa.stft(y, n_fft=n_fft, hop_length=hop)) ** 2
    return S, librosa.fft_frequencies(sr=sr, n_fft=n_fft), sr


def bandes_demi_tons(S, freqs, mode="bin", midi_min=MIDI_MIN, n=F_BANDES):
    """Reduit S a n lignes, une par demi-ton.

    mode="bin"   : garde le bin le plus energetique du demi-ton. V reste un
                   |X|^2, donc de loi exponentielle dans le modele de la these.
    mode="somme" : somme les bins du demi-ton. V n'est plus exponentiel, et la
                   statistique KS n'a plus la bonne loi de reference.
    """
    V = np.empty((n, S.shape[1]))
    f_sel = np.empty(n)
    for i in range(n):
        bas, haut = librosa.midi_to_hz([midi_min + i - 0.5, midi_min + i + 0.5])
        idx = np.flatnonzero((freqs >= bas) & (freqs < haut))
        k = idx[S[idx].mean(axis=1).argmax()]
        f_sel[i] = freqs[k]
        V[i] = S[k] if mode == "bin" else S[idx].sum(axis=0)
    return V / V.mean(), f_sel


def is_div(V, Vh):
    R = V / Vh
    return float((R - np.log(R) - 1).mean())


def is_nmf(V, K, niter=500, seed=0, eps=EPS):
    """IS-NMF batch, mises a jour multiplicatives, colonnes de W de somme 1.

    La normalisation de W est compensee dans H : le cout enregistre est celui
    du couple (W, H) courant.
    """
    rng = np.random.default_rng(seed)
    V = V + eps
    F, N = V.shape
    W = rng.gamma(1.0, size=(F, K)) + 0.1
    W /= W.sum(axis=0)
    H = (rng.random((K, N)) + 0.1) * V.mean(axis=0)
    cout = [is_div(V, W @ H + eps)]
    for _ in range(niter):
        Vi = 1.0 / (W @ H + eps)
        H *= (W.T @ (V * Vi**2)) / (W.T @ Vi)
        Vi = 1.0 / (W @ H + eps)
        W *= ((V * Vi**2) @ H.T) / (Vi @ H.T)
        s = W.sum(axis=0)
        W /= s
        H *= s[:, None]
        cout.append(is_div(V, W @ H + eps))
    return W, H, np.array(cout)


def meilleur(V, K, essais=5, **kw):
    """Meilleure solution (cout final minimal) sur plusieurs initialisations."""
    return min((is_nmf(V, K, seed=s, **kw) for s in range(essais)),
               key=lambda r: r[2][-1])


def ks(V, W, H, eps=EPS):
    """Statistique KS entre V/(WH) et la loi exponentielle de moyenne 1."""
    return float(stats.kstest(((V + eps) / (W @ H + eps)).ravel(), "expon").statistic)


def nom_note(midi):
    noms = ["do", "do#", "ré", "ré#", "mi", "fa", "fa#", "sol", "sol#", "la", "la#", "si"]
    return f"{noms[midi % 12]}{midi // 12 - 1}"
