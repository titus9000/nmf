"""Modele source-filtre polyphonique : une excitation commune, un filtre par lamelle.

    x(t) = somme_i g_i (e * h_k(i))(t - t_i) + bruit

e : excitation commune, courte (RIF). h_k : reponse impulsionnelle de la lamelle k,
un seul mode amorti, h_k(t) = exp(-t / tau_k) sin(2 pi f_k t). C'est un modele de
convolution : e passe par les filtres, il ne s'ajoute pas a eux.

Ambiguite : (e * c, c^-1 * h_k) donne le meme son pour tout filtre c commun aux
lamelles. On la leve en imposant la forme de h_k (deux poles, phase nulle, aucun
zero) : tout ce qui n'est pas ce mode va dans e. Il ne reste qu'un gain.
"""
import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import scipy.linalg as sl
import scipy.signal as sg

FS = 16000           # l'enregistrement est vide au-dessus de 7,5 kHz
DUREE = 0.6          # duree maximale d'une reponse de lamelle (s)
AVANT, L = 32, 224   # e couvre [-2 ms, +12 ms] autour de la date de l'attaque


def reponse(f, tau, n=int(DUREE * FS)):
    t = np.arange(n) / FS
    return np.exp(-t / tau) * np.sin(2 * np.pi * f * t)


# ---------------------------------------------------------------- 1. qui joue, quand, avec quelle amplitude
def _atome(f, tau, n):
    t = np.arange(n) / FS
    d = np.exp(-t / tau)
    return np.stack([d * np.cos(2 * np.pi * f * t), d * np.sin(2 * np.pi * f * t)], 1)


class Resonances:
    """Pincements choisis un par un (poursuite orthogonale) sur la partie libre du son.

    Les 12 ms qui suivent chaque date sont masquees : la, l'excitation agit encore.
    Repincer une lamelle l'arrete d'abord : la reponse precedente est coupee."""

    def __init__(self, x, dates, f, tau, masque=int(0.012 * FS)):
        self.x, self.n = x, np.asarray(dates)
        self.f, self.tau = np.array(f, float), np.array(tau, float)
        self.w = np.ones(len(x))
        for n in self.n:
            self.w[max(0, n - 16):n + masque] = 0
        self.c = {}                                  # (instant, lamelle) -> (cos, sin)
        self.D = int(DUREE * FS)

    def fin(self, i, k):
        s = [j for j, q in self.c if q == k and j > i]
        lim = self.n[i] + self.D if not s else min(self.n[i] + self.D, self.n[min(s)])
        return min(lim, len(self.x))

    def rendu(self, sauf=()):
        y = np.zeros(len(self.x))
        for (i, k), c in self.c.items():
            if (i, k) not in sauf:
                a, b = self.n[i], self.fin(i, k)
                y[a:b] += _atome(self.f[k], self.tau[k], b - a) @ c
        return y

    def reajuster(self, cles):
        """Moindres carres conjoints sur un groupe de pincements voisins."""
        cles = sorted(cles)
        a = min(self.n[i] for i, _ in cles)
        b = max(self.fin(i, k) for i, k in cles)
        B = np.zeros((b - a, 2 * len(cles)))
        autres = np.zeros(b - a)
        for (i, k), c in self.c.items():
            u, v = self.n[i], self.fin(i, k)
            if v <= a or u >= b:
                continue
            m = _atome(self.f[k], self.tau[k], v - u)[max(0, a - u):b - u]
            p = max(u, a) - a
            if (i, k) in cles:
                j = 2 * cles.index((i, k))
                B[p:p + len(m), j:j + 2] = m
            else:
                autres[p:p + len(m)] += m @ c
        w = self.w[a:b]
        G = (B * w[:, None]).T @ B
        s = np.linalg.solve(G + 1e-3 * np.trace(G) / len(G) * np.eye(len(G)), (B * w[:, None]).T @ (self.x[a:b] - autres))
        for j, cle in enumerate(cles):
            self.c[cle] = s[2 * j:2 * j + 2]

    def voisins(self, i, rayon=0.35):
        return [q for q in self.c if abs(self.n[q[0]] - self.n[i]) < rayon * FS]

    def poursuivre(self, nmax=600, seuil=3e-4):
        """Ajoute le pincement qui explique le plus d'energie, jusqu'a `seuil` du total."""
        E = (self.w * self.x**2).sum()
        at = [_atome(f, t, self.D) for f, t in zip(self.f, self.tau)]
        gain = np.zeros((len(self.n), len(self.f)))

        def scores(ii, r):
            for i in ii:
                s, w = r[self.n[i]:self.n[i] + self.D], self.w[self.n[i]:self.n[i] + self.D]
                for k, B in enumerate(at):
                    B = B[:len(s)]
                    # une lamelle arretee par le pincement suivant : on n'ecoute que jusque-la
                    m = self.fin(i, k) - self.n[i]
                    G = (B[:m] * w[:m, None]).T @ B[:m]
                    p = B[:m].T @ (w[:m] * s[:m])
                    gain[i, k] = 0 if (i, k) in self.c or m < 400 else p @ np.linalg.solve(G + 1e-9 * np.eye(2), p)
        r = self.x - self.rendu()
        scores(range(len(self.n)), r)
        while len(self.c) < nmax:
            i, k = np.unravel_index(gain.argmax(), gain.shape)
            if gain[i, k] < seuil * E:
                break
            self.c[i, k] = np.zeros(2)
            self.reajuster(self.voisins(i))
            r = self.x - self.rendu()
            scores(np.flatnonzero(np.abs(self.n - self.n[i]) < 1.0 * FS), r)
        return r

    def affiner(self, k, df=(-1.5, -.5, -.2, 0, .2, .5, 1.5), dt=(.7, .85, 1, 1.18, 1.4)):
        """Frequence et amortissement de la lamelle k : meilleure valeur sur une petite grille."""
        cles = [q for q in self.c if q[1] == k]
        if not cles:
            return
        r = self.x - self.rendu(sauf=cles)
        best = (np.inf,)
        f0, t0 = self.f[k], self.tau[k]
        for f in f0 + np.array(df):
            for t in t0 * np.array(dt):
                e = 0
                sol = {}
                for i, _ in cles:
                    a, b = self.n[i], self.fin(i, k)
                    B, w, s = _atome(f, t, b - a), self.w[a:b], r[a:b]
                    c = np.linalg.solve((B * w[:, None]).T @ B + 1e-9 * np.eye(2), B.T @ (w * s))
                    sol[i, k] = c
                    e -= (B.T @ (w * s)) @ c
                if e < best[0]:
                    best = (e, f, t, sol)
        _, self.f[k], self.tau[k], sol = best
        self.c.update(sol)


# ---------------------------------------------------------------- 2. deconvolution de l'excitation commune
APRES = 400                                      # fenetre d'ajustement : [-2 ms, +25 ms]
NW = AVANT + APRES
NF = 2048
DECAL = np.arange(-24, 24.5, 0.5)                # recalage de chaque pincement, en echantillons


def _tf(s):
    return np.fft.rfft(s, NF)


def _decale(S, d):
    """Retarde de d echantillons (fractionnaires) un signal donne par sa TF."""
    w = 2 * np.pi * np.arange(NF // 2 + 1) / NF
    return np.fft.irfft(S * np.exp(-1j * w * np.asarray(d)[..., None]), NF)


class Pincements:
    """Fenetres d'attaque, une par instant, d'ou l'on a retire les notes deja en cours."""

    def __init__(self, x, dates, c, f, tau, ringing):
        """c : (instant, lamelle) -> amplitude ; ringing(i) : ce qui sonne encore a l'instant i."""
        self.qui, self.y, self.i = [], [], []
        for i in sorted({q[0] for q in c}):
            a = dates[i] - AVANT
            if a < 0 or a + NW > len(x):
                continue
            y = x[a:a + NW] - ringing(i)[a:a + NW]
            self.i.append(i)
            self.y.append(y / np.linalg.norm(y))
            self.qui.append(sorted((k for j, k in c if j == i), key=lambda k: -np.hypot(*c[i, k])))
        self.y = np.array(self.y)
        n = np.arange(APRES + 64)
        t = n / FS
        self.hs = np.array([_tf(np.exp(-t / u) * np.sin(2 * np.pi * g * t)) for g, u in zip(f, tau)])
        self.hc = np.array([_tf(np.exp(-t / u) * np.cos(2 * np.pi * g * t)) for g, u in zip(f, tau)])


def placer(P, e, lesquels, phase_libre=False, tours=2):
    """Excitation fixee : meilleurs gains et recalages de chaque instant.

    Une seule valeur par note, le gain g_k : y = somme_k g_k (e * h_k)(t - d_k).
    phase_libre : deux valeurs par note (h_k en sinus et en cosinus), pour comparer.
    e : (L,) ou (K, L), une excitation par lamelle. Renvoie {i: ([(recalage, gains)], modele)}."""
    cache, out = {}, {}

    def base(k):
        if k not in cache:
            E = _tf(e[k] if e.ndim == 2 else e)
            B = np.stack([_decale(E * h[k], DECAL)[:, :NW] for h in ((P.hs, P.hc) if phase_libre else (P.hs,))], 2)
            G = np.einsum("dnc,dne->dce", B, B)
            c = G.shape[1]
            cache[k] = B, np.linalg.inv(G + 1e-6 * np.trace(G, axis1=1, axis2=2)[:, None, None] * np.eye(c) + 1e-15 * np.eye(c))
        return cache[k]
    for i in lesquels:
        ks = P.qui[i]
        par, parts = [None] * len(ks), np.zeros((len(ks), NW))
        for _ in range(tours if len(ks) > 1 else 1):
            for m, k in enumerate(ks):
                B, Gi = base(k)
                p = np.tensordot(B, P.y[i] - parts.sum(0) + parts[m], (1, 0))
                g = np.einsum("dce,de->dc", Gi, p)
                j = int((g * p).sum(1).argmax())
                par[m], parts[m] = (DECAL[j], g[j]), B[j] @ g[j]
        out[i] = par, parts.sum(0)
    return out


def excitation(P, places, ridge=1e-2):
    """Deconvolution : moindres carres sur e, gains et recalages fixes, toutes les notes ensemble."""
    A = []
    for i, (par, _) in places.items():
        s = sum(_decale(g[0] * P.hs[k] + (g[1] * P.hc[k] if len(g) > 1 else 0), d) for k, (d, g) in zip(P.qui[i], par))
        A.append(sl.toeplitz(s[:NW], np.r_[s[0], s[:-L:-1]]))
    A, y = np.vstack(A), np.concatenate([P.y[i] for i in places])
    G = A.T @ A
    e = np.linalg.solve(G + ridge * np.trace(G) / L * np.eye(L), A.T @ y)
    return e / np.linalg.norm(e)


def impulsion():
    e = np.zeros(L)
    e[AVANT] = 1.0
    return e


def _alterner(a):
    P, train, e, tours, libre = a
    J = []
    for _ in range(tours):
        pl = placer(P, e, train, libre)
        J.append(np.mean([1 - ((P.y[i] - pl[i][1]) ** 2).sum() for i in train]))
        e = excitation(P, pl)
    return J, e


def apprendre(P, train, departs=12, tours=5, fin=8, phase_libre=False):
    """Alterne (gains, recalages) et excitation, depuis plusieurs departs.

    Le probleme n'est pas convexe : un recalage peut se tromper d'une periode. Un
    depart = une impulsion, ou l'excitation deconvoluee d'UNE attaque a une seule
    note. On garde le meilleur depart, puis on continue."""
    imp = impulsion()
    seuls = [i for i in train if len(P.qui[i]) == 1]
    q = placer(P, imp, seuls, True)
    seuls.sort(key=lambda i: ((P.y[i] - q[i][1]) ** 2).sum())        # les plus propres d'abord
    init = [imp] + [excitation(P, {i: ([(0.0, np.ones(1))], None)}) for i in seuls[:departs]]
    J, e = max((_alterner((P, train, e, tours, phase_libre)) for e in init), key=lambda z: z[0][-1])
    J2, e = _alterner((P, train, e, fin, phase_libre))
    return e, np.array(J + J2)


def par_lamelle(P, train, e, K, mini=5):
    """Une excitation par lamelle, en partant de la commune (gardee si trop peu d'attaques)."""
    E = np.tile(e, (K, 1))
    for k in range(K):
        ii = [i for i in train if P.qui[i][0] == k]
        for _ in range(4 if len(ii) >= mini else 0):
            E[k] = excitation(P, placer(P, E, ii))
    return E


def explique(P, pl):
    """Part d'energie expliquee, par instant : les 25 ms, puis les 5 premieres ms seules."""
    z = AVANT + int(0.005 * FS)
    p = lambda y, m: 1 - ((y - m) ** 2).sum() / (y ** 2).sum()
    return np.array([[p(P.y[i], m), p(P.y[i][:z], m[:z])] for i, (_, m) in pl.items()])


def _pli(a):
    P, tr, te, K = a
    e, _ = apprendre(P, tr)
    el, _ = apprendre(P, tr, phase_libre=True)
    m = {"impulsion": (impulsion(), False), "excitation commune": (e, False), "excitation par lamelle": (par_lamelle(P, tr, e, K), False),
         "impulsion, phase libre": (impulsion(), True), "excitation commune, phase libre": (el, True)}
    return te, {n: explique(P, placer(P, q, te, l)) for n, (q, l) in m.items()}


def valider(P, K, plis=4, processus=4):
    """Validation croisee : l'excitation est apprise sans les attaques qu'elle doit expliquer."""
    n = np.random.default_rng(0).permutation(len(P.y)) % plis
    t = [(P, list(np.flatnonzero(n != p)), list(np.flatnonzero(n == p)), K) for p in range(plis)]
    with ProcessPoolExecutor(processus) as ex:
        r = list(ex.map(_pli, t))
    out = {m: np.zeros((len(P.y), 2)) for m in r[0][1]}
    for te, d in r:
        for m, v in d.items():
            out[m][te] = v
    return out


def reproductibilite(P):
    """Part des premieres ms d'une attaque prevue par une AUTRE attaque, simplement
    recalee et mise a l'echelle : mediane pour la meme lamelle, puis pour une autre."""
    meme, autre = [], []
    u0, u1, v1 = AVANT - 8, AVANT + 80, AVANT + 104
    for a in range(len(P.y)):
        u = P.y[a][u0:u1]
        for b in range(len(P.y)):
            if a != b:
                v = P.y[b][:v1]
                c = sg.correlate(v, u, "valid") ** 2 / (np.convolve(v ** 2, np.ones(len(u)), "valid") * (u ** 2).sum() + 1e-15)
                (meme if P.qui[a][0] == P.qui[b][0] else autre).append(c.max())
    return float(np.median(meme)), float(np.median(autre))


# ---------------------------------------------------------------- 3. dates, simulation
def dater_fin(x, instants, separation=80):
    """Recale des dates (s) sur la plus forte montee de l'enveloppe, a l'echantillon pres."""
    env = np.convolve(np.abs(sg.hilbert(x)), np.ones(24) / 24, "same")
    out = []
    for t in instants:
        a = int((t - 0.012) * FS)
        if a > 600:
            out.append(a + int(np.argmax(np.diff(np.convolve(env[a:a + int(0.03 * FS)], np.ones(8) / 8, "same")))))
    n = np.unique(out)
    return n[np.r_[True, np.diff(n) > separation]]


def encore(M):
    """encore(i) : ce qui sonne deja a l'instant i, d'apres les resonances ajustees."""
    def f(i):
        y = np.zeros(len(M.x))
        for (j, k), c in M.c.items():
            if j < i and M.n[i] - M.n[j] < 0.62 * FS:
                a, b = M.n[j], M.fin(j, k)
                y[a:b] += _atome(M.f[k], M.tau[k], b - a) @ c
        return y
    return f


def nettes(M, hausse=9, libre=400):
    """Instants ou l'energie monte d'au moins `hausse` dB, sans autre attaque pendant 25 ms."""
    en = lambda a, b: (M.x[max(a, 0):b] ** 2).mean() + 1e-12
    suiv = np.r_[np.diff(M.n), 9999]
    return {i for i, n in enumerate(M.n) if suiv[i] > libre and 10 * np.log10(en(n, n + 400) / en(n - 400, n - 32)) > hausse}


def pincements(x, M, garder):
    c = {q: v for q, v in M.c.items() if q[0] in garder}
    return Pincements(x, M.n, c, M.f, M.tau, encore(M))


def simuler(M, e, bruit=0.35, seed=2):
    """Meme morceau, memes lamelles, excitation connue ; dates bougees de +-0,75 ms."""
    r, y = np.random.default_rng(seed), np.zeros(len(M.x))
    E = np.abs(np.fft.rfft(e, FS))
    for (i, k), c in M.c.items():
        a, b = M.n[i], M.fin(i, k)
        s = np.convolve(reponse(M.f[k], M.tau[k], b - a), e) * np.hypot(*c) / max(E[int(M.f[k])], 1e-3)
        a += int(r.integers(-12, 13)) - AVANT
        m = min(len(s), len(y) - a)
        y[a:a + m] += s[:m]
    return y + bruit * np.sqrt((y ** 2).mean()) * r.standard_normal(len(y))


def resynthese(M, e):
    """Le morceau entier, rejoue par convolution : somme_i g_i (e * h_k)(t - t_i)."""
    y = np.zeros(len(M.x))
    w = np.arange(L) / FS
    for (i, k), c in M.c.items():
        a, b = M.n[i], M.fin(i, k)
        h = reponse(M.f[k], M.tau[k], b - a)
        fondu = np.minimum(1, np.arange(b - a)[::-1] / 80)       # arret doux quand la lamelle est repincee
        s = np.convolve(h * fondu, e) * np.hypot(*c) / abs((e * np.exp(-2j * np.pi * M.f[k] * w)).sum())
        a -= AVANT
        m = min(len(s), len(y) - max(a, 0))
        y[max(a, 0):max(a, 0) + m] += s[:m]
    return y
