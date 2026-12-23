"""Source-filtre note par note : une excitation commune, un filtre par lamelle.

Chaque segment ne contient qu'une attaque (une note, ou deux notes synchrones) :
    x_s(t) = g_s (e * h_k)(t - t_s),   h_k(t) = exp(-t/tau_k) sin(2 pi f_k t), t >= 0
L'attaque est datee par son debut large bande ; ensuite, gain, date (a +-0,6 ms)
et excitation sont alternes. e est la solution d'un moindres carres lineaire.
"""
import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import numpy as np
import scipy.signal as sg
from scipy.linalg import toeplitz

import scipy.ndimage as nd

FS = 24000
FS0 = 48000                     # datation et suppression des queues, avant reduction a FS
AVANT = int(.003 * FS)          # le segment commence 3 ms avant l'attaque


def filtre(f, tau, n):
    t = np.arange(n) / FS
    return np.exp(-t / tau) * np.sin(2 * np.pi * f * t)


def decaler(y, d):
    """Decale y de d echantillons (fractionnaire) vers la droite, par FFT."""
    n = len(y) + 64
    return np.fft.irfft(np.fft.rfft(y, n) * np.exp(-2j * np.pi * np.fft.rfftfreq(n) * d), n)[:len(y)]


def gabarit(e, h, n):
    """e * h, place pour que e commence AVANT - 24 echantillons apres le debut du segment."""
    y = np.zeros(n)
    c = sg.fftconvolve(e, h)[:n - (AVANT - 24)]
    y[AVANT - 24:AVANT - 24 + len(c)] = c
    return y


def caler(y, g, dmax=14.4, pas=.25):
    """Meilleurs gain et decalage (en echantillons, +-0,6 ms) de g pour expliquer y."""
    best = (np.inf, 0., 0.)
    for d in np.arange(-dmax, dmax + pas / 2, pas):
        u = decaler(g, d)
        a = max(0., (u @ y) / (u @ u + 1e-20))
        r = ((y - a * u) ** 2).sum()
        if r < best[0]:
            best = (r, a, d)
    return best[1], best[2]


MONTEE = 4e-3                   # s ; la regularisation de e croit en exp(t / MONTEE)


def excitation(Y, H, par, L, ridge=1e-3):
    """Moindres carres sur e, gains et decalages connus.

    La regularisation croit avec le temps. Sinon, e s'acheve par une impulsion parasite qui
    corrige apres coup le niveau de la resonance : c'est l'ambiguite entre e et h_k."""
    A, b = np.zeros((L, L)), np.zeros(L)
    n = len(Y[0])
    for y, h, (a, d) in zip(Y, H, par):
        u = np.zeros(n)
        u[AVANT - 24:] = h[:n - AVANT + 24]
        u = a * decaler(u, d) / np.linalg.norm(y)
        M = toeplitz(u, np.r_[u[0], np.zeros(L - 1)])
        A += M.T @ M
        b += M.T @ y / np.linalg.norm(y)
    poids = np.exp(np.maximum(np.arange(L) - 24, 0) / FS / MONTEE)
    return np.linalg.solve(A + ridge * np.trace(A) / L * np.diag(poids), b)


def apprendre(Y, H, L, tours=12, ridge=1e-3):
    e = np.zeros(L)
    e[24] = 1
    for _ in range(tours):
        par = [caler(y, gabarit(e, h, len(y))) for y, h in zip(Y, H)]
        e = excitation(Y, H, par, L, ridge)
        e /= np.linalg.norm(e)
    return e


def explique(y, g, bornes=((0, 5), (0, 25))):
    """Part d'energie expliquee, dans des fenetres en ms apres l'attaque (gain cale sur 0-25 ms)."""
    a, d = caler(y, g)
    r = y - a * decaler(g, d)
    out = []
    for u, v in bornes:
        s = slice(AVANT - 12 + int(u * FS / 1000), AVANT + int(v * FS / 1000))
        out.append(1 - (r[s] ** 2).sum() / (y[s] ** 2).sum())
    return out


def pli(a):
    """Apprend e sans les segments `test`, puis explique ceux-ci. Un pli = une lamelle exclue."""
    Y, H, test, L, ridge = a
    tr = [i for i in range(len(Y)) if i not in test]
    e = apprendre([Y[i] for i in tr], [H[i] for i in tr], L, ridge=ridge) if L > 1 else np.r_[np.zeros(24), 1.]
    return [(i, explique(Y[i], gabarit(e, H[i], len(Y[i])))) for i in test], e


def caler_accord(y, gs, ecart=0., dmax=14.4, pas=.6):
    """Deux notes : gains libres positifs, date commune (+-0,6 ms), seconde note decalee
    d'au plus `ecart` echantillons par rapport a la premiere. Rend la prediction."""
    best, pred = np.inf, None
    e2 = np.arange(-ecart, ecart + pas / 2, pas) if ecart else [0.]
    n = len(y) + 64
    fr = np.fft.rfftfreq(n)
    G = [np.fft.rfft(g, n) for g in gs]
    dec = lambda k, d: np.fft.irfft(G[k] * np.exp(-2j * np.pi * fr * d), n)[:len(y)]
    for d in np.arange(-dmax, dmax + pas / 2, pas):
        u = dec(0, d)
        for b in e2:
            v = dec(1, d + b)
            A = np.array([[u @ u, u @ v], [u @ v, v @ v]]) + 1e-12 * np.eye(2)
            c = np.linalg.solve(A, [u @ y, v @ y])
            if (c < 0).any():           # une seule note active
                cu, cv = max(0, u @ y / A[0, 0]), max(0, v @ y / A[1, 1])
                c = np.array([cu, 0]) if cu ** 2 * A[0, 0] > cv ** 2 * A[1, 1] else np.array([0, cv])
            p = c[0] * u + c[1] * v
            r = ((y - p) ** 2).sum()
            if r < best:
                best, pred = r, p
    return pred


def accord(a):
    """(y, [g1, g2], ecart) -> parts expliquees 0-5 et 0-25 ms."""
    y, gs, ecart = a
    r = y - caler_accord(y, gs, ecart)
    s5 = slice(AVANT - 12, AVANT + int(.005 * FS))
    s25 = slice(AVANT - 12, AVANT + int(.025 * FS))
    return [1 - (r[s] ** 2).sum() / (y[s] ** 2).sum() for s in (s5, s25)]


# --- du signal aux segments ---------------------------------------------------------

def enveloppe(y, f, n=1536):
    """Niveau (dB) dans une bande etroite autour de f, une valeur par milliseconde."""
    w = sg.get_window("hann", n)
    t = np.arange(len(y)) / FS0
    return 20 * np.log10(np.abs(sg.fftconvolve(y * np.exp(-2j * np.pi * f * t), w / w.sum(), "same")[::48]) + 1e-7)


def montee_fine(y, f, t):
    """Instant de montee maximale dans la bande de f, a +-60 ms de t (fenetre de 8 ms)."""
    i0 = int((t - .06) * FS0)
    s = y[i0:i0 + int(.12 * FS0)]
    w = np.hanning(384)
    q = np.abs(np.convolve(s * np.exp(-2j * np.pi * f * np.arange(len(s)) / FS0), w / w.sum(), "same"))
    l = np.log(q + 1e-5)
    h = 48
    d = (l[2 * h:] - l[:-2 * h]) * (q[2 * h:] > .25 * q.max())
    return (i0 + int(d.argmax()) + h) / FS0


def dater(y, predits, freq, debut, fin, passes=2):
    """Associe a chaque pincement predit par le cylindre une montee reelle de sa frequence.

    Rend une liste de dict(t, q, montee, niveau). Les pincements sans montee nette (15 dB)
    sont omis. Deux passes : la seconde corrige la derive locale entre cylindre et son."""
    hauteurs = sorted(set(freq.values()))
    M = {}
    for f in hauteurs:
        b = enveloppe(y, f)
        n = len(b)
        d = b[np.minimum(np.arange(n) + 22, n - 1)] - b[np.maximum(np.arange(n) - 22, 0)]
        p, _ = sg.find_peaks(d, height=15, distance=60)
        niv = b[np.minimum(p + 30, n - 1)]
        ok = (p > debut * 1000) & (p < fin * 1000) & (niv > max(np.quantile(b, .97) - 24, -58))
        M[f] = [(i / 1000, float(d[i]), float(v)) for i, v in zip(p[ok], niv[ok])]
    # jumelles et quasi-unissons (< 1 %) partagent les memes montees
    fam = {f: min(g for g in hauteurs if abs(g / f - 1) < .01) for f in hauteurs}
    decal = np.zeros(len(predits))
    for _ in range(passes):
        ev, pris = [], set()
        for (t0, q), o in zip(predits, decal):
            f = fam[freq[q]]
            c = [(abs(t - t0 - o) - .004 * m, i) for i, (t, m, _) in enumerate(M[f])
                 if abs(t - t0 - o) < .3 and (f, i) not in pris]
            if c:
                i = min(c)[1]
                pris.add((f, i))
                ev.append((M[f][i], q, t0))
        a = np.array([[t0, m[0] - t0] for m, _, t0 in ev])
        decal = np.array([np.median(a[np.argsort(abs(a[:, 0] - t0))[:7], 1]) for t0, _ in predits])
    out = [dict(t=montee_fine(y, freq[q], m[0]), q=q, montee=m[1], niveau=m[2]) for m, q, _ in ev]
    return sorted(out, key=lambda e: e["t"])


def queue(y, ev, t, freq, dur, pre=.09, garde=.004):
    """Prolonge jusqu'a t + dur ce qui sonnait avant t : une sinusoide amortie par lamelle
    deja pincee, calee sur [t - 90 ms, t - 4 ms]. Rend le signal sans ces queues."""
    prec = [b for b in ev if t - 6 < b["t"] < t - .02]
    deb = max([b["t"] for b in prec] + [t - 9]) + .012
    n0, n1, n2 = (int(round(v * FS0)) for v in (t - min(pre, t - deb), t - garde, t + dur))
    s = y[n1:n2]
    if n1 - n0 < 900 or not prec:
        return s.copy()
    k = np.arange(n2 - n0) / FS0
    B = np.column_stack([g(2 * np.pi * f * k) * np.exp(-k / .3)
                         for f in sorted({freq[b["q"]] for b in prec}) for g in (np.cos, np.sin)])
    m = n1 - n0
    c = np.linalg.solve(B[:m].T @ B[:m] + 1e-3 * m * np.eye(B.shape[1]), B[:m].T @ y[n0:n1])
    return s - (B @ c)[m:]


def segment(y, aigu, ev, t, freq, dur=.045):
    """Segment de `dur` s a FS, sans les queues, cale sur le debut large bande (> 5 kHz)."""
    s = queue(y, ev, t, freq, .12)
    p = int(.004 * FS0)
    h = nd.uniform_filter1d(np.abs(aigu[int(round(t * FS0)) - p:][:int(.016 * FS0)]), 24)
    n0 = int(np.argmax(h > .3 * h.max()))
    n = AVANT + int(dur * FS)
    v = sg.resample_poly(np.r_[np.zeros(480), s], 1, 2)[(480 + n0) // 2 - AVANT:][:n]
    return v / np.linalg.norm(v)


def amortissement(y, ev, e, f):
    """Constante de temps (s) sur l'enveloppe, de 20 ms a l'attaque suivante (0,8 s au plus)."""
    suiv = min([b["t"] - e["t"] for b in ev if b["t"] > e["t"] + .001] + [1.])
    fin = min(suiv - .02, .8)
    b = enveloppe(y[int((e["t"] - .05) * FS0):int((e["t"] + 1) * FS0)], f, 960)
    i = np.arange(70, int(50 + 1000 * fin))
    if len(i) < 60:
        return np.nan, 0.
    p = np.polyfit(i / 1000, b[i] * np.log(10) / 20, 1)[0]
    return (-1 / p if p < -.3 else np.nan), fin


def groupes(ev, ecart=.08):
    g = []
    for e in ev:
        if g and e["t"] - g[-1][-1]["t"] < ecart:
            g[-1].append(e)
        else:
            g.append([e])
    return g


def rejouer(y, ev, freq, tau, e, dur=1.5):
    """Tous les pincements par convolution : x = somme g_i (e * h_i)(t - t_i), gains >= 0
    estimes ensemble par moindres carres. y a FS ; rend le signal rejoue."""
    from scipy.optimize import nnls
    n = int(dur * FS)
    G = {q: sg.fftconvolve(e, filtre(freq[q], tau[q], n))[:n] for q in {v["q"] for v in ev}}
    d = [int(round(v["t"] * FS)) - 24 for v in ev]
    # recalage a +-1,5 ms sur le signal
    for i, v in enumerate(ev):
        g = G[v["q"]][:int(.03 * FS)]
        s = y[d[i] - 36:d[i] + 36 + len(g)]
        d[i] += int(np.argmax(sg.correlate(s, g, "valid"))) - 36
    A, b = np.zeros((len(ev),) * 2), np.zeros(len(ev))
    for i, v in enumerate(ev):
        gi = G[v["q"]]
        s = y[d[i]:d[i] + n]
        b[i] = gi[:len(s)] @ s
        for j in range(i, len(ev)):
            o = d[j] - d[i]
            if 0 <= o < n:
                A[i, j] = A[j, i] = gi[o:] @ G[ev[j]["q"]][:n - o]
            elif -n < o < 0:
                A[i, j] = A[j, i] = gi[:n + o] @ G[ev[j]["q"]][-o:]
    c = nnls(np.linalg.cholesky(A + 1e-6 * np.trace(A) / len(A) * np.eye(len(A))).T,
             np.linalg.solve(np.linalg.cholesky(A + 1e-6 * np.trace(A) / len(A) * np.eye(len(A))), b))[0]
    z = np.zeros(len(y) + n)
    for i, v in enumerate(ev):
        z[d[i]:d[i] + n] += c[i] * G[v["q"]]
    return z[:len(y)], c
