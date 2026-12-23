"""Prise tres lente : les notes se lisent directement sur le son, puis leur suite est
alignee sur la suite des picots, sans rien supposer du tempo."""
import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import numpy as np
import scipy.ndimage as nd
import scipy.signal as sg

import cylindre as CY

FS = 48000
# une frequence par hauteur ; les lamelles doublees (2080 et 2093, 1868 et 1874) partagent la leur
HAUTEURS = [467.3, 627, 703, 832.3, 934, 1050.4, 1110, 1246, 1570, 1660.5, 1870., 2089., 2218, 2476]


def attaques(y):
    """Debuts large bande (> 5 kHz) : montee d'au moins 10 dB en 6 ms, a la milliseconde."""
    h = sg.sosfiltfilt(sg.butter(4, 5000, "high", fs=FS, output="sos"), y)
    L = 10 * np.log10(nd.uniform_filter1d(h ** 2, 96)[::48] + 1e-12)
    p, _ = sg.find_peaks(L[6:] - L[:-6], height=10, distance=25)
    t = []
    for u in p / 1000:
        if not t or u - t[-1] >= .02:
            t.append(u)
    return np.array(t)


def raie(s, f):
    """Niveau (dB) et frequence du maximum du spectre de s, a +-0,6 % (ou +-6 Hz) de f."""
    w, k = np.hanning(len(s)), np.arange(len(s))
    g = np.arange(f * .994, f * 1.006, .5) if f > 1500 else np.arange(f - 6, f + 6.1, .5)
    E = np.exp(-2j * np.pi * np.outer(g, k) / FS) @ (s * w) / w.sum() * 2
    i = np.argmax(np.abs(E))
    return 20 * np.log10(abs(E[i]) + 1e-9), g[i]


def notes(y, t, fin):
    """(instant, hauteur, frequence mesuree, niveau) des notes nouvelles a chaque attaque.

    Une note est nouvelle si sa raie monte d'au moins 10 dB. On ecarte les harmoniques et ce
    qui est 18 dB sous la note la plus forte de l'attaque (resonance par sympathie)."""
    brut = []
    for i, u in enumerate(t):
        j, d = int(u * FS), int(.09 * FS)
        s, a = y[j + 480:j + 480 + d], y[max(0, j - 240 - d):j - 240]
        if u > fin or len(a) < 3000 or len(s) < 3000:
            continue
        L, A = (np.array([raie(v, f)[0] for f in HAUTEURS]) for v in (s, a))
        duree = min((t[i + 1] if i + 1 < len(t) else fin) - u - .02, 1.2)
        for k in np.flatnonzero((L > -62) & (L - A > 10) & (L > L.max() - 20)):
            if not any(m[1] == k and u - m[0] < .25 for m in brut[-6:]):
                brut.append((u, int(k), raie(y[j + 720:j + 720 + int(max(duree, .09) * FS)], HAUTEURS[k])[1], L[k]))
    out = []
    for n in brut:
        q = [m for m in brut if abs(m[0] - n[0]) < .12]
        harm = any(abs(n[2] - h * m[2]) < 1.5 * h + 1 and m[3] > n[3] - 1.5 and m[1] != n[1] for m in q for h in (2, 3, 4))
        if not harm and n[3] >= max(max(m[3] for m in q) - 18, -52):
            out.append(n)
    return out


def suite_picots(rangees, lamelles, tours=3):
    """Suite des picots sur plusieurs tours : (rangee, hauteur, lamelle)."""
    h = lambda q: int(np.argmin(np.abs(np.log(np.array(HAUTEURS) / CY.FREQ[q]))))
    o = np.argsort(rangees)
    return [(rangees[i] + CY.TOUR * k, h(lamelles[i]), int(lamelles[i])) for k in range(tours) for i in o]


def aligner(entendues, picots, egal=2., note_en_trop=1.2, picot_muet=.7):
    """Alignement de deux suites de hauteurs (programmation dynamique, debut et fin libres).

    Deux notes voisines peuvent s'echanger : l'ordre dans un accord n'est pas sur.
    Rend le score et les couples (note, picot)."""
    n, p = len(entendues), len(picots)
    D, B = np.zeros((n + 1, p + 1)), np.zeros((n + 1, p + 1), int)
    D[1:, 0] = -note_en_trop * np.arange(1, n + 1)
    for i in range(1, n + 1):
        for j in range(1, p + 1):
            c = [D[i - 1, j - 1] + (egal if entendues[i - 1] == picots[j - 1] else -9),
                 D[i - 1, j] - note_en_trop, D[i, j - 1] - picot_muet]
            if i > 1 and j > 1 and entendues[i - 1] == picots[j - 2] and entendues[i - 2] == picots[j - 1] \
                    and entendues[i - 1] != entendues[i - 2]:
                c.append(D[i - 2, j - 2] + 2 * egal - .2)
            B[i, j], D[i, j] = int(np.argmax(c)), max(c)
    i, j, out = n, int(D[n].argmax()), []
    score = D[n, j]
    while i > 0 and j > 0:
        if B[i, j] == 0:
            out.append((i - 1, j - 1)); i -= 1; j -= 1
        elif B[i, j] == 1:
            i -= 1
        elif B[i, j] == 2:
            j -= 1
        else:
            out += [(i - 1, j - 2), (i - 2, j - 1)]; i -= 2; j -= 2
    return score, sorted(out)


def retard(y, t, f):
    """Retard (ms) entre le bruit large bande date a t et la montee de la lamelle a mi-hauteur.

    Il ne depend d'aucun modele d'excitation : il sert a ecarter les notes mal datees."""
    j = int(t * FS)
    b = sg.butter(2, [f * .9, f * 1.1], "band", fs=FS, output="sos")
    s = np.abs(sg.hilbert(sg.sosfiltfilt(b, y[j - 9600:j + 14400])))[9600 - 1440:][:1440 + 4800]
    return (np.argmax(s > s.max() / 2) - 1440) / 48
