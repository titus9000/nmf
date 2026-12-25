"""Transformee temps-frequence a fenetre variable, et IS-NMF a pleine resolution.

Une trame n a son centre c_n et sa longueur L_n : courte pres d'une attaque, longue
ailleurs. C'est un repere de Gabor non stationnaire (Balazs et al., 2011). Une STFT
ordinaire est le cas ou toutes les longueurs sont egales : meme code partout.

Deux regles rendent les trames comparables entre elles :
- fenetres d'energie 1 (somme g^2 = 1) : une densite spectrale garde la meme valeur
  quelle que soit la longueur, comme le demande la divergence d'Itakura-Saito ;
- L_n frequences par trame et un pas de L_n / 4 : meme redondance partout, donc
  aucune duree du son ne pese plus qu'une autre dans la vraisemblance.
"""
import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import scipy.signal as sg
import scipy.sparse as sp
from scipy import stats
from scipy.ndimage import median_filter
from scipy.optimize import linear_sum_assignment

FS = 16000                          # l'enregistrement est vide au-dessus de 7,5 kHz
L_MIN, L_MAX = 256, 8192            # 16 ms a 512 ms
BORD = 2 * L_MAX                    # silence ajoute aux deux bouts
BANDE = (350.0, 7500.0)


def fenetre(L):
    g = sg.windows.hann(L, sym=False)
    return g / np.sqrt((g**2).sum())


# ---------------------------------------------------------------- ou placer les trames
def attaques(x, seuil=0.8, ecart=0.03):
    """Dates (echantillons) des attaques : hausses du log-spectre sur trames de 32 ms.

    Remplacable par toute autre liste de dates, par exemple celles d'une video."""
    L, pas = 512, 64
    f, _, X = sg.stft(x, FS, nperseg=L, noverlap=L - pas)
    P = np.abs(X[(f > BANDE[0]) & (f < BANDE[1])]) ** 2
    A = np.log(P + 1e-3 * P.mean())
    d = np.maximum(A[:, 4:] - A[:, :-4], 0).mean(axis=0)
    q = sg.find_peaks(d, height=seuil, distance=max(1, int(ecart * FS / pas)))[0]
    return (q + 4) * pas


def pavage(N, dates, l_min=L_MIN, l_max=L_MAX, avant=1.0, apres=4.0):
    """Centres et longueurs des trames.

    Une trame centree en t prend la plus grande puissance de 2 telle que sa demi-longueur
    ne depasse pas `avant` fois la distance a l'attaque suivante, ni `apres` fois la
    distance a l'attaque precedente. avant = 1 : aucune trame ne voit une attaque avant
    l'heure. apres > 1 : une trame peut deborder sur ce qui precede une attaque passee."""
    dates = np.sort(np.asarray(dates, float))
    c, L, t = [], [], 0
    while t < N + l_min:
        i = np.searchsorted(dates, t)
        d = min(avant * (dates[i] - t) if i < len(dates) else np.inf,
                apres * (t - dates[i - 1]) if i else np.inf)
        l = int(2 ** np.floor(np.log2(np.clip(2 * d, l_min, l_max))))
        c.append(t)
        L.append(l)
        t += l // 4
    return np.array(c), np.array(L)


def pavage_fixe(N, L):
    c = np.arange(0, N + L // 4, L // 4)
    return c, np.full(len(c), L)


# ---------------------------------------------------------------- la transformee et son inverse
class Transformee:
    """Coefficients ranges par longueur de fenetre : X[L] est de taille (L/2+1, nb de trames)."""

    def __init__(self, N, centres, longueurs):
        self.N, self.L = N, sorted(set(longueurs.tolist()))
        self.c = {l: centres[longueurs == l] for l in self.L}
        self.D = np.zeros(N + 2 * BORD)                 # diagonale de l'operateur de repere
        for l in self.L:
            i = self._i(l)
            z = np.broadcast_to(l * fenetre(l)[:, None] ** 2, i.shape)
            self.D += np.bincount(i.ravel(), z.ravel(), len(self.D))

    def _i(self, l):
        return self.c[l][None, :] - l // 2 + BORD + np.arange(l)[:, None]

    def directe(self, x):
        z = np.pad(x, BORD)
        return {l: np.fft.rfft(z[self._i(l)] * fenetre(l)[:, None], axis=0) for l in self.L}

    def inverse(self, X):
        y = np.zeros(self.N + 2 * BORD)
        for l in self.L:
            z = l * np.fft.irfft(X[l], l, axis=0) * fenetre(l)[:, None]
            y += np.bincount(self._i(l).ravel(), z.ravel(), len(y))
        return (y / np.maximum(self.D, 1e-12))[BORD:BORD + self.N]


def bins(l):
    """Frequences utiles d'une trame de longueur l."""
    f = np.arange(l // 2 + 1) * FS / l
    return (f >= BANDE[0]) & (f <= BANDE[1])


def flou(l, l_ref=L_MAX):
    """Matrice B : ce qu'une fenetre de longueur l voit d'une densite spectrale fine.

    E|X[f]|^2 = somme_f' |g^(f - f')|^2 S(f'), g^ etant la TF de la fenetre. S est
    donnee sur la grille de l_ref ; les lignes de B sont de somme 1 (hors bords)."""
    n = np.abs(np.fft.fft(fenetre(l), l_ref)) ** 2 / l_ref
    lig, col = np.flatnonzero(bins(l)), np.flatnonzero(bins(l_ref))
    B = n[(lig[:, None] * (l_ref // l) - col[None, :]) % l_ref]
    return sp.csr_matrix(np.where(B > 1e-7, B, 0))


# ---------------------------------------------------------------- IS-NMF, W commun a toutes les longueurs
def bruit(x, part=0.05, l=4096):
    """eps[f] sur la grille fine : mediane des trames calmes / ln 2, lissee en frequence."""
    P = np.abs(Transformee(len(x), *pavage_fixe(len(x), l)).directe(x)[l]) ** 2
    P = P[:, 4:-4]
    e = P[bins(l)].sum(axis=0)
    m = np.median(P[:, e <= np.quantile(e, part)], axis=1) / np.log(2)
    m = median_filter(m, 41)
    f = np.arange(l // 2 + 1) * FS / l
    return np.interp(np.flatnonzero(bins(L_MAX)) * FS / L_MAX, f, m)


def puissances(X):
    return {l: np.abs(X[l][bins(l)]) ** 2 for l in X}


def modele(B, W, H, eps):
    return {l: (B[l] @ W) @ H[l] + (B[l] @ eps)[:, None] for l in B}


def cout(V, Vh):
    n = sum(v.size for v in V.values())
    return sum(float((V[l] / Vh[l] - np.log(V[l] / Vh[l]) - 1).sum()) for l in V) / n


def is_nmf(V, B, K, eps, W=None, H=None, niter=200, seed=0, fige_W=False, fige_H=False):
    """V[l] ~ B[l] W H[l] + B[l] eps : un seul W, vu a travers la fenetre de chaque trame.

    Avec une seule longueur et B = identite, c'est l'IS-NMF habituelle."""
    rng = np.random.default_rng(seed)
    V = {l: np.maximum(v, 1e-14) for l, v in V.items()}
    F = len(eps)
    if W is None:
        W = rng.gamma(1.0, size=(F, K)) + 0.1
    W = W / W.sum(axis=0)
    if H is None:
        H = {l: (rng.random((K, v.shape[1])) + 0.1) * v.mean(axis=0) * F / K for l, v in V.items()}
    J = []
    for _ in range(niter):
        if not fige_H:
            for l in V:
                BW = B[l] @ W
                Vi = 1 / (BW @ H[l] + (B[l] @ eps)[:, None])
                H[l] = np.maximum(H[l] * (BW.T @ (V[l] * Vi**2)) / (BW.T @ Vi), 1e-30)
        if not fige_W:
            num, den = 0, 0
            for l in V:
                Vi = 1 / ((B[l] @ W) @ H[l] + (B[l] @ eps)[:, None])
                num = num + B[l].T @ ((V[l] * Vi**2) @ H[l].T)
                den = den + B[l].T @ (Vi @ H[l].T)
            W = np.maximum(W * num / np.maximum(den, 1e-300), 1e-14)
            s = W.sum(axis=0)
            W, H = W / s, {l: h * s[:, None] for l, h in H.items()}
        J.append(cout(V, modele(B, W, H, eps)))
    return W, H, np.array(J)


def pics(x, K, plates=1, l=2 * L_MAX, f_max=2600.0, relief=0.2):
    """Depart de W : un pic du spectre moyen par colonne, et `plates` colonnes plates.

    Une lamelle est presque une raie. A pleine resolution, partir de raies evite les
    minima locaux d'un depart au hasard. Renvoie W sur la grille fine et les frequences."""
    P = np.abs(Transformee(len(x), *pavage_fixe(len(x), l)).directe(x)[l]) ** 2
    f, p = np.arange(l // 2 + 1) * FS / l, np.log(P.mean(axis=1) + 1e-20)
    q = sg.find_peaks(p, prominence=relief)[0]
    q = q[(f[q] > BANDE[0]) & (f[q] < f_max)]
    q = np.sort(q[np.argsort(-p[q])[:K - plates]])
    g = np.flatnonzero(bins(L_MAX)) * FS / L_MAX
    W = np.full((len(g), K), 1e-4)
    W[:, len(q):] = 1.0
    W[:, :len(q)] += np.exp(-0.5 * ((g[:, None] - f[q]) / 3.0) ** 2)
    return W, f[q]


class Analyse:
    """Un son, une transformee, et ce qu'il faut pour en faire l'IS-NMF.

    `trames` : une longueur de fenetre (STFT ordinaire), ou (centres, longueurs)."""

    def __init__(self, x, trames):
        self.x = x
        self.T = Transformee(len(x), *(pavage_fixe(len(x), trames) if isinstance(trames, int) else trames))
        self.X = self.T.directe(x)
        self.V, self.B = puissances(self.X), {l: flou(l) for l in self.T.L}
        self.eps = bruit(x)

    def nmf(self, K, depart="pics", **kw):
        W = pics(self.x, K)[0] if depart == "pics" else None
        self.W, self.H, self.J = is_nmf(self.V, self.B, K, self.eps, W=W, **kw)
        return self

    def sources(self):
        return separer(self.T, self.X, self.B, self.W, self.H, self.eps)

    def activations(self):
        """Toutes les trames dans l'ordre du temps : instants (s), H (K x trames)."""
        c = np.concatenate([self.T.c[l] for l in self.V])
        o = np.argsort(c, kind="stable")
        return c[o] / FS, np.hstack([self.H[l] for l in self.V])[:, o]

    def raffiner(self, l):
        """Seconde passe : W garde, H reestime sur des trames de longueur l (W vu a travers elles)."""
        b = Analyse(self.x, l)
        b.W, b.H, b.J = is_nmf(b.V, b.B, self.W.shape[1], b.eps, W=self.W, niter=100, fige_W=True)
        return b

    def ks(self):
        """Distance de Kolmogorov-Smirnov entre V / modele et la loi exponentielle."""
        Vh = modele(self.B, self.W, self.H, self.eps)
        return stats.kstest(np.concatenate([(self.V[l] / Vh[l]).ravel() for l in self.V]), "expon").statistic


def demi_tons(l, midi_min=68, n=32):
    """Matrice qui somme les frequences d'une trame par demi-ton."""
    f = np.flatnonzero(bins(l)) * FS / l
    b = 440 * 2 ** ((midi_min - 0.5 + np.arange(n + 1) - 69) / 12)
    return sp.csr_matrix(((f >= b[:-1, None]) & (f < b[1:, None])).astype(float))


def basse_resolution(a, K, niter=150, l=4096):
    """IS-NMF sur 32 demi-tons, puis W a pleine resolution avec H fixe, dans l'analyse `a`.

    Depart : une colonne par demi-ton, dans l'ordre de leur energie."""
    b, D = Analyse(a.x, l), demi_tons(l)
    V = D @ b.V[l]
    q = np.argsort(-V.mean(axis=1))[:K]
    _, H, _ = is_nmf({l: V}, {l: sp.identity(len(V), format="csr")}, K, D @ (b.B[l] @ b.eps),
                     W=np.eye(len(V))[:, q] + 1e-2, niter=niter)
    H = {r: np.array([np.exp(np.interp(a.T.c[r], b.T.c[l], np.log(h + 1e-12))) for h in H[l]]) for r in a.V}
    a.W, a.H, a.J = is_nmf(a.V, a.B, K, a.eps, W=np.ones((len(a.eps), K)), H=H, niter=50, fige_H=True)
    return a


def separer(T, X, B, W, H, eps):
    """Filtre de Wiener : un son par composante."""
    Vh = modele(B, W, H, eps)
    out = []
    for k in range(W.shape[1]):
        Y = {}
        for l in X:
            Y[l] = np.zeros_like(X[l])
            Y[l][bins(l)] = X[l][bins(l)] * np.outer(B[l] @ W[:, k], H[l][k]) / Vh[l]
        out.append(T.inverse(Y))
    return np.array(out)


def lancer(fonction, taches, processus=4):
    with ProcessPoolExecutor(processus) as ex:
        return list(ex.map(fonction, taches))


def montee(t, h, t0, avant=0.1, apres=0.1):
    """Date (s) de la montee de h autour de t0 : la ou h franchit le milieu, en dB,
    entre son niveau d'avant et son maximum d'apres. nan si h monte de moins de 6 dB."""
    u = np.arange(t0 - avant, t0 + apres, 0.001)
    a = np.interp(u, t, 10 * np.log10(h + 1e-12))
    haut = int(a.argmax())
    if haut < 5:
        return np.nan
    bas = int(a[:haut].argmin())
    a = np.maximum(a, a[haut] - 30)                      # sous -30 dB, rien d'audible
    if a[haut] - a[bas] < 6:
        return np.nan
    return u[bas + int(np.argmax(a[bas:haut + 1] >= (a[bas] + a[haut]) / 2))]


# ---------------------------------------------------------------- verite connue
# frequences et amortissements trouves dans source_filtre.ipynb, et nombre de pincements
LAMELLES = np.array([
    [592.5, .119, 1], [627.0, .202, 3], [703.0, .333, 3], [832.6, .281, 11], [934.5, .238, 5],
    [1050.1, .238, 16], [1110.3, .283, 12], [1245.6, .201, 14], [1569.8, .071, 10], [1660.7, .083, 27],
    [1869.2, .101, 40], [1874.9, .238, 32], [2083.2, .172, 18], [2088.5, .071, 9], [2217.0, .145, 7],
    [2476.2, .119, 3]])


def simuler(dates, N, seed=0, attaque=0.10, fond=1e-3):
    """Lamelles a un mode amorti, pincees aux `dates` ; repincer une lamelle l'arrete.

    Renvoie (sources, pincements), pincements = liste (date, lamelle). Sources : une ligne par lamelle, puis le bruit des pincements (2 ms,
    surtout au-dessus de 2 kHz), puis le bruit de fond. Le melange est leur somme."""
    r = np.random.default_rng(seed)
    f, tau, n = LAMELLES.T
    S = np.zeros((len(f) + 2, N))
    choc, joue = np.zeros(N), []
    for t0 in np.asarray(dates, int):
        for k in r.choice(len(f), size=1 + (r.random() < 0.35), replace=False, p=n / n.sum()):
            joue.append((int(t0), int(k)))
            a = np.exp(0.5 * r.standard_normal())
            t = np.arange(N - t0) / FS
            S[k, t0:] = a * np.exp(-t / tau[k]) * np.sin(2 * np.pi * f[k] * t + r.uniform(0, 2 * np.pi))
        m = min(400, N - t0)
        choc[t0:t0 + m] += r.standard_normal(m) * np.exp(-np.arange(m) / 32) * np.exp(0.5 * r.standard_normal())
    choc = sg.sosfilt(sg.butter(2, 2000, "high", fs=FS, output="sos"), choc)
    E = (S**2).sum()
    S[-2] = choc * np.sqrt(attaque * E / (choc**2).sum())
    b = r.standard_normal(N)
    S[-1] = b * np.sqrt(fond * E / (b**2).sum())
    return S, joue


def sdr(ref, est):
    return 10 * np.log10(np.maximum((ref**2).sum(-1), 1e-20) / np.maximum(((ref - est) ** 2).sum(-1), 1e-20))


def masques_ideaux(S, T):
    """Meilleur filtre de Wiener possible avec cette transformee : sources connues."""
    X = T.directe(S.sum(axis=0))
    tot, P = {l: 1e-20 for l in X}, []
    for s in S:
        P.append({l: np.abs(v) ** 2 for l, v in T.directe(s).items()})
        tot = {l: tot[l] + P[-1][l] for l in X}
    return np.array([T.inverse({l: X[l] * p[l] / tot[l] for l in X}) for p in P])


def apparier(S, Y):
    """SDR de chaque source avec la composante qui lui correspond le mieux (une a une)."""
    M = np.array([sdr(s, Y) for s in S])
    M[(S**2).sum(axis=1) == 0] = np.nan                  # lamelle jamais pincee
    i, j = linear_sum_assignment(-np.maximum(np.nan_to_num(M, nan=-10), -10))
    out = np.full(len(S), -10.0)
    out[i] = M[i, j]
    return out
