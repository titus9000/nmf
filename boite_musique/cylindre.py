"""Melodie lue sur le cylindre (video) et calee sur un enregistrement.

`picots.csv` donne, pour chaque picot d'un tour, sa rangee (0 a 569, un tour = 570)
et sa lamelle (1 = la plus courte, 18 = la plus longue). La vitesse de rotation est
inconnue : `suivre` retrouve la position du cylindre au cours du temps en maximisant
les montees d'energie observees a la frequence de chaque lamelle pincee.
"""
import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import numpy as np
import scipy.ndimage as nd
import scipy.signal as sg

TOUR = 570
FS = 48000
PAS = 240                    # 5 ms
# frequence (Hz) de chaque lamelle, 1 a 18 ; la lamelle 2 reste incertaine (2218 ou 2476)
FREQ = {1: 2476.2, 2: 2218.0, 3: 2218.0, 4: 2083.0, 5: 2093.0, 6: 1875.0, 7: 1869.2, 8: 1661.0,
        9: 1661.0, 10: 1570.0, 11: 1245.6, 12: 1110.3, 13: 1050.4, 14: 934.4, 15: 832.6,
        16: 703.0, 17: 627.3, 18: 467.3}


def lire(chemin):
    a = np.genfromtxt(chemin, delimiter=",", names=True)
    return a["rangee"], a["lamelle"].astype(int)


def montees(y, f, n=3072):
    """Montee d'energie (log) dans une bande etroite autour de f, centree et reduite."""
    t = np.arange(len(y)) / FS
    w = sg.get_window("hann", n)
    e = np.abs(sg.fftconvolve(y * np.exp(-2j * np.pi * f * t), w / w.sum(), "same")[::PAS]) ** 2
    l = np.log10(e + 2 * np.quantile(e, .2) + 1e-20)
    d = np.maximum(np.r_[l[8:], np.full(8, l[-1])] - np.r_[np.full(8, l[0]), l[:-8]], 0)
    d = nd.maximum_filter1d(d, 17)
    return (d - d.mean()) / d.std()


def suivre(rangees, lamelles, M, pas=.04, G=4, vitesses=np.arange(9), flou=8, pv=.8, cout=1.5):
    """Viterbi sur (position, vitesse). M : {lamelle: montees}. Chaque picot coute `cout` :
    tourner plus vite que la musique ne rapporte donc rien. Rend score, instants, position."""
    NP, K = TOUR * G, len(vitesses)
    n = len(next(iter(M.values())))
    Nt = int(n * PAS / FS / pas)
    cell = (rangees * G).round().astype(int) % NP
    S = {q: np.clip(nd.maximum_filter1d(m, 2 * flou + 1), -1, 4) - cout for q, m in M.items()}
    tix = np.minimum(((np.arange(Nt) + .5) * pas * FS / PAS).astype(int), n - 1)
    pos, D = np.arange(NP), np.zeros((K, NP))
    retour = np.zeros((Nt, K, NP), np.int8)
    trans = pv * np.abs(np.arange(K)[:, None] - np.arange(K))
    for t in range(Nt):
        e = np.zeros(NP)
        for c, q in zip(cell, lamelles):
            if q in S:
                e[c] += S[q][tix[t]]
        cs = np.r_[0, np.cumsum(np.r_[e, e])]
        z = D[:, None, :] - trans[:, :, None]
        b = z.argmax(0)
        m = np.take_along_axis(z, b[None], 0)[0]
        D = np.empty_like(D)
        for k, v in enumerate(vitesses):
            s = (pos - v) % NP
            D[k] = m[k][s] + cs[s + v] - cs[s]
            retour[t, k] = b[k][s]
    k, p = np.unravel_index(D.argmax(), D.shape)
    score, q, vv = D.max(), p, np.zeros(Nt, int)
    for t in range(Nt - 1, -1, -1):
        vv[t] = vitesses[k]
        b = retour[t, k, q]
        q = (q - vitesses[k]) % NP
        k = b
    return score, np.arange(Nt + 1) * pas, (np.r_[0, np.cumsum(vv)] + q) / G


def pincements(rangees, lamelles, t, position):
    """Instants predits : (secondes, lamelle), dans l'ordre."""
    o = []
    for r, q in zip(rangees, lamelles):
        for tour in range(int(position[-1] // TOUR) + 2):
            v = r + tour * TOUR
            if position[0] < v < position[-1]:
                o.append((float(np.interp(v, position, t)), int(q)))
    return sorted(o)
