"""Un critere de conditionnement de l'IS-NMF calcule sur les donnees seules.

d_IS(x|y) = x/y - log(x/y) - 1 a pour derivee seconde en y : (2x - y) / y^3.
Deux constantes distinctes portent le nom d'epsilon ; on les separe partout :
  bruit[f] : niveau de bruit de l'enregistrement, ajoute au MODELE seulement ;
  eps      : regularisation, ajoutee aux donnees ET au modele (celle de la these).
V est toujours ramene a une moyenne de 1 : eps est donc relatif a cette moyenne.
"""
import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")   # le parallelisme est entre taches
from concurrent.futures import ProcessPoolExecutor

import librosa
import numpy as np
from scipy.optimize import linear_sum_assignment

import boite


# ---------------------------------------------------------------- donnees
def donnees(chemin, part=0.02):
    """V (32 demi-tons, bins sommes, moyenne 1) et bruit[f], memes choix que conditionnement.py."""
    S, freqs, _ = boite.spectrogramme(chemin)
    bords = librosa.midi_to_hz(boite.MIDI_MIN - 0.5 + np.arange(boite.F_BANDES + 1))
    bandes = [np.flatnonzero((freqs >= a) & (freqs < b)) for a, b in zip(bords[:-1], bords[1:])]
    V = np.array([S[b].sum(axis=0) for b in bandes], dtype=float)
    E = V.sum(axis=0)
    calmes = E <= np.quantile(E, part)
    bruit = np.array([len(b) * np.median(S[b][:, calmes]) / np.log(2) for b in bandes])
    g = V.mean()
    return V / g, bruit[:, None] / g


# ---------------------------------------------------------------- criteres
def courbure(x, y):
    """Derivee seconde de d_IS(x|y) par rapport a y."""
    return (2 * x - y) / y**3


def kappa_donnees(V, eps=0.0, axe=0):
    """((max + eps) / (min + eps))^2, une valeur par trame (axe=0) ou par bande (axe=1).

    En y = x, la hessienne de d_IS(x + eps | y + eps) est diag(1 / (x + eps)^2) :
    c'est exactement son conditionnement."""
    A = V + eps
    return (A.max(axis=axe) / A.min(axis=axe)) ** 2


def efficacite(V, bruit, eps):
    """Part de l'information gardee par bande quand on ajoute eps des deux cotes.

    Le score (x - y) / (y + eps)^2 reste de moyenne nulle : eps n'introduit pas de
    biais, il augmente la variance. Rapport des variances asymptotiques pour le
    gain d'une bande, avec y remplace par x : 1 = maximum de vraisemblance."""
    s = np.maximum(V - bruit, 0)
    A = (s**2 / (V + eps) ** 2).sum(axis=1)
    B = (s**2 * V**2 / (V + eps) ** 4).sum(axis=1)
    return A**2 / (B * (s**2 / V**2).sum(axis=1))


def trames_pures(V, K):
    """K colonnes de V les plus extremes (projections successives, SPA)."""
    X = V / V.sum(axis=0)
    R, choix = X.copy(), []
    for _ in range(K):
        j = int((R**2).sum(axis=0).argmax())
        choix.append(j)
        u = R[:, j] / np.linalg.norm(R[:, j])
        R = R - np.outer(u, u @ R)
    return X[:, choix]


def separation_masques(W, H, b, seuil=1e-2):
    """Mediane sur les trames de la plus petite valeur propre du recouvrement des
    masques de Wiener (1 = disjoints, 0 = indiscernables), composantes actives."""
    b = np.broadcast_to(b, (W.shape[0], 1))[:, 0]
    out = []
    for h in H.T:
        act = h >= seuil * (h.sum() + b.sum())
        if act.sum() > 1:
            M = W[:, act] * h[act]
            M = M / (W @ h + b)[:, None]
            out.append(np.linalg.eigvals((M.T @ M) / M.sum(axis=0)[:, None]).real.min())
    return float(np.median(out))


def separation_donnees(V, K, bruit, eps=0.0):
    """Meme mesure sans NMF : les trames pures servent de dictionnaire."""
    W = trames_pures(V, K)
    _, H, _ = is_nmf(V + eps, K, bruit + eps, niter=100, W=W, fixe=True)
    return separation_masques(W, H[:, ::5], bruit + eps)


# ---------------------------------------------------------------- algorithmes
def is_nmf(V, K, b, niter=500, seed=0, W=None, H=None, fixe=False):
    """IS-NMF multiplicative, modele W H + b avec b fixe (b n'est PAS ajoute a V)."""
    rng = np.random.default_rng(seed)
    if W is None:
        W = rng.gamma(1.0, size=(len(V), K)) + 0.1
        W = W / W.sum(axis=0)
    if H is None:
        H = (rng.random((K, V.shape[1])) + 0.1) * V.mean(axis=0)
    J = []
    for _ in range(niter):
        Vi = 1 / (W @ H + b)
        H = np.maximum(H * (W.T @ (V * Vi**2)) / (W.T @ Vi), 1e-14)
        if not fixe:
            Vi = 1 / (W @ H + b)
            W = np.maximum(W * ((V * Vi**2) @ H.T) / (Vi @ H.T), 1e-14)
            s = W.sum(axis=0)
            W, H = W / s, H * s[:, None]
        J.append(boite.is_div(V, W @ H + b))
    return W, H, np.array(J)


def continuation(V, K, bruit, depart=1.0, fin=1e-5, paliers=10, niter=1500, seed=0):
    """eps diminue de `depart` a `fin`, puis derniers 20 % des iterations a eps = 0."""
    W = H = None
    for eps in np.geomspace(depart, fin, paliers):
        W, H, _ = is_nmf(V + eps, K, bruit + eps, int(0.8 * niter / paliers), seed, W, H)
    return is_nmf(V, K, bruit, int(0.2 * niter), seed, W, H)


def descente(V, W, b, algo, niter):
    """Trouve H, W connu, toutes les trames en parallele ; rend le cout par trame.

    algo : "gradient" (projete), "gradient log" (en log h) ou "multiplicatif"."""
    cout = lambda h: (lambda r: (r - np.log(r) - 1).sum(axis=0))(V / (W @ h + b))
    h = np.ones((W.shape[1], 1)) * V.sum(axis=0) / W.shape[1]
    pas, J = np.full(V.shape[1], 1e-3), cout(h)
    traj = [J]
    for _ in range(niter):
        y = W @ h + b
        if algo == "multiplicatif":
            h = np.maximum(h * (W.T @ (V / y**2)) / (W.T @ (1 / y)), 1e-14)
            J = cout(h)
        else:
            g = W.T @ (1 / y - V / y**2) * (h if algo == "gradient log" else 1.0)
            pas, reste, h2 = np.minimum(2 * pas, 1e12), np.ones(len(J), bool), h.copy()
            for _ in range(60):                       # recherche lineaire (Armijo), par trame
                if algo == "gradient":
                    c = np.maximum(h - pas * g, 0)
                    pente = (g * (c - h)).sum(axis=0)
                else:
                    c = np.maximum(h * np.exp(np.clip(-pas * g, -5, 5)), 1e-14)
                    pente = -pas * (g * g).sum(axis=0)
                Jc = cout(c)
                ok = reste & (Jc <= J + 1e-4 * pente + 1e-13)
                h2[:, ok], J, reste = c[:, ok], np.where(ok, Jc, J), reste & ~ok
                if not reste.any():
                    break
                pas = np.where(reste, pas / 2, pas)
            h = h2
        traj.append(J)
    return np.array(traj)


# ---------------------------------------------------------------- mesures
def cosinus(W, Wref):
    """Cosinus de chaque colonne de Wref avec sa partenaire dans W."""
    n = lambda A: A / np.linalg.norm(A, axis=0)
    C = n(Wref).T @ n(W)
    return C[linear_sum_assignment(-C)]


def accord(Ws):
    """Cosinus moyen entre les W de toutes les paires d'initialisations."""
    return float(np.mean([cosinus(a, b).mean() for i, a in enumerate(Ws) for b in Ws[:i]]))


def paralleliser(f, taches, processus=4):
    with ProcessPoolExecutor(processus) as ex:
        return list(ex.map(f, taches))


def essai_eps(t):
    """(V, V de validation, bruit, K, eps ou "continuation", graine) -> W, cout de validation.

    Validation : W fige, H reappris sur des trames jamais vues, cout mesure SANS
    eps : tous les reglages sont donc juges sur la meme fonction."""
    V, Vv, bruit, K, eps, graine = t
    if eps == "continuation":
        W, _, _ = continuation(V, K, bruit, seed=graine)
    else:
        W, _, _ = is_nmf(V + eps, K, bruit + eps, 1500, graine)
    return W, is_nmf(Vv, K, bruit, 300, W=W, fixe=True)[2][-1]


def essai_probleme(t):
    """Un probleme simule : criteres sur les donnees, puis difficulte observee."""
    V, bruit, W_vrai = t
    K = W_vrai.shape[1]
    s = [is_nmf(V, K, bruit, 1200, g) for g in range(4)]
    # iterations pour que le cout soit a 1 % de sa baisse totale restante apres 10 iterations
    it = np.median([10 + np.argmax(J[10:] <= J[-1] + 0.01 * (J[10] - J[-1])) for *_, J in s])
    return dict(kappa=np.median(kappa_donnees(V)), separation=separation_donnees(V, K, bruit),
                iterations=it, accord=accord([z[0] for z in s]),
                cosinus=np.mean([cosinus(z[0], W_vrai).mean() for z in s]))
