"""Partiels des lamelles : harmoniques entiers ou modes propres ? Mesure sur des notes seules."""
import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import numpy as np
import scipy.ndimage as nd
import scipy.signal as sg
from scipy.optimize import brentq

NF = 1 << 17


def spectre(s):
    w = sg.get_window("blackmanharris", len(s))
    return 20 * np.log10(np.abs(np.fft.rfft(s * w, NF)) / w.sum() * 2 + 1e-12)


def partiels(x, fs, t, duree=.08):
    """(frequences, niveaux en dB) des pics nouveaux apres l'attaque t.

    Un pic compte s'il depasse de 15 dB la mediane locale (600 Hz) et de 10 dB ce qui sonnait
    juste avant l'attaque, a 30 Hz pres : les notes precedentes sont ainsi ecartees."""
    fr = np.arange(NF // 2 + 1) * fs / NF
    n, i = int(duree * fs), int((t + .006) * fs)
    A, B = spectre(x[i:i + n]), spectre(x[int((t - .012) * fs) - n:][:n])
    med = np.interp(fr, fr[::8], nd.median_filter(A[::8], size=int(600 / fr[8])))
    avant = nd.maximum_filter1d(B, int(60 / fr[1]))
    p, _ = sg.find_peaks(A, distance=int(60 / fr[1]))
    p = p[(fr[p] > 300) & (fr[p] < 40000) & (A[p] > med[p] + 15) & (A[p] > avant[p] + 10)]
    return fr[p], A[p]


def raie(x, fs, t, f, ecart=.004, duree=.15):
    """Frequence du maximum spectral a +-ecart (relatif) de f."""
    n = int(duree * fs)
    s = x[int((t + .01) * fs):][:n] * sg.get_window("blackmanharris", n)
    g = np.arange(f * (1 - ecart), f * (1 + ecart), max(.25, f * ecart / 200))
    return g[np.abs(np.exp(-2j * np.pi * np.outer(g, np.arange(n)) / fs) @ s).argmax()]


def poutre(mu, n=4):
    """Rapports f_n / f_1 d'une poutre uniforme encastree, avec au bout une masse mu fois la sienne.

    mu = 0 : poutre encastree-libre, racines de 1 + cos(b) ch(b) = 0."""
    g = lambda b: 1 + np.cos(b) * np.cosh(b) + mu * b * (np.cos(b) * np.sinh(b) - np.sin(b) * np.cosh(b))
    B = np.linspace(.05, 14, 6000)
    v = np.array([g(b) / np.cosh(b) for b in B])
    z = np.flatnonzero(v[:-1] * v[1:] < 0)[:n]
    r = np.array([brentq(g, B[i], B[i + 1]) for i in z])
    return (r / r[0]) ** 2


def parts(x, fs, t, f, a, b, limite=5500.):
    """Part d'energie entre t+a et t+b : (fondamentale, sous elle, entre elle et `limite`, au-dessus)."""
    s = x[int((t + a) * fs):int((t + b) * fs)]
    P = np.abs(np.fft.rfft(s * np.hanning(len(s)), 1 << 15)) ** 2
    g, w = np.fft.rfftfreq(1 << 15, 1 / fs), max(400, 2.2 / (b - a)) / 2
    P, g = P[g > 350], g[g > 350]
    return [P[m].sum() / P.sum() for m in (abs(g - f) < w, g <= f - w, (g >= f + w) & (g < limite), g >= limite)]
