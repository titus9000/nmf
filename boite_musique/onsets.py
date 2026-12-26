"""Attaques de la NMF ramenees au tour de cylindre, et piste d'attaques a reecouter."""
import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import librosa
import numpy as np
import scipy.ndimage as nd
from scipy.optimize import linear_sum_assignment

import cylindre as CY


def midi(f):
    return int(round(69 + 12 * np.log2(f / 440)))


def attendus(rangees, lamelles, t, position):
    """Pincements prevus par le cylindre : (instant, hauteur MIDI, picot, tour), tries."""
    o = [(float(np.interp(r + j * CY.TOUR, position + np.arange(len(position)) * 1e-9, t)), midi(CY.FREQ[q]), i, j)
         for i, (r, q) in enumerate(zip(rangees, lamelles)) for j in range(int(position[-1] // CY.TOUR) + 1)
         if position[0] < r + j * CY.TOUR < position[-1]]
    return np.array(sorted(o))


def apparier(at, T, hauteurs, tol):
    """Couples (attaque, pincement) de meme hauteur, a moins de `tol` s, un pour un."""
    c = []
    for h in np.unique(at[:, 1]):
        a, b = np.flatnonzero(at[:, 1] == h), np.flatnonzero(hauteurs == h)
        if len(b):
            D = np.abs(at[a, 0][:, None] - T[b])
            i, j = linear_sum_assignment(np.where(D <= tol, D ** 2, 10.))
            c += [(a[u], b[v]) for u, v in zip(i, j) if D[u, v] <= tol]
    return np.array(c, int).reshape(-1, 2)


def affiner(at, PR, t, position, tols=(.3, .25, .2, .15, .12, .1, .08, .08), largeur=.8):
    """Alterne association, derive lente du temps et petite correction de chaque picot.

    Rend les couples, les instants corriges et la derive du temps."""
    PT, PH, PI = PR[:, 0], PR[:, 1], PR[:, 2].astype(int)
    v = nd.gaussian_filter1d(np.gradient(position, t), 25)
    v = np.maximum(np.interp(PT, t, v), 15)
    dr, T = np.zeros(PI.max() + 1), PT.copy()
    for tol in tols:
        P = apparier(at, T, PH, tol)
        q = P[:, 1]
        r = at[P[:, 0], 0] - PT[q] - dr[PI[q]] / v[q]
        dt = np.zeros(len(PT))
        for i, u in enumerate(PT):
            w = np.exp(-.5 * ((PT[q] - u) / largeur) ** 2)
            m = np.median(r[w > .3]) if (w > .3).any() else 0.
            dt[i] = m + (w * np.clip(r - m, -.15, .15)).sum() / max(w.sum(), 1e-9)
        e = (at[P[:, 0], 0] - PT[q] - dt[q]) * v[q]
        for i in range(len(dr)):
            m = PI[q] == i
            if m.sum() >= 2:
                dr[i] = np.clip(np.median(e[m]) * m.sum() / (m.sum() + 1), -12, 12)
        T = PT + dt + dr[PI] / v
    return apparier(at, T, PH, tols[-1]), T, dt


def recurrence(at, PR, dt, t, position, tol=5):
    """Nombre de tours ou la meme hauteur revient au meme endroit (tol en rangees, ~0,1 s)."""
    x = np.interp(at[:, 0], np.maximum.accumulate(PR[:, 0] + dt), PR[:, 0])
    p = np.interp(x, t, position)
    phase = p % CY.TOUR
    tour = np.minimum((p - position[0]) // CY.TOUR, round((position[-1] - position[0]) / CY.TOUR) - 1).astype(int)
    d = np.abs(phase[:, None] - phase)
    ok = (np.minimum(d, CY.TOUR - d) <= tol) & (at[:, 1][:, None] == at[:, 1])
    return np.array([len(set(tour[m])) for m in ok]), tour, phase


def piste(instants, hauteurs, sures, duree, sr=44100):
    """Une note breve par attaque sure, un clic sec et sans hauteur par attaque douteuse."""
    y = np.zeros(int(duree * sr) + sr)
    k = np.arange(int(.18 * sr)) / sr
    c = np.arange(int(.012 * sr)) / sr
    clic = np.random.default_rng(0).normal(0, 1, len(c)) * np.exp(-c / .002) * .5
    for t, h, s in zip(instants, hauteurs, sures):
        n = clic if not s else np.sin(2 * np.pi * librosa.midi_to_hz(h) * k) * np.exp(-k / .045) * np.minimum(k / .001, 1) * .5
        i = int(round(t * sr))
        y[i:i + len(n)] += n
    return y[:int(duree * sr)]


def superposer(original, attaques):
    """Stereo : l'enregistrement a gauche, les attaques a droite."""
    n = min(len(original), len(attaques))
    norme = lambda v: .8 * v[:n] / np.abs(v[:n]).max()
    return np.column_stack([norme(original), norme(attaques)])
