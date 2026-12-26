"""Mieux conditionner l'IS-NMF : somme des bins, bruit eps[f], penalites.

Modele : V[f, n] = somme des |X|^2 des bins de la bande f, de moyenne
Vh = W H + eps[f] et de loi gamma de forme alpha[f]. La log-vraisemblance
gamma est alpha[f] * d_IS(V, Vh) a une constante pres : on reste en IS-NMF,
avec un poids par bande.
"""
import librosa
import numpy as np
from scipy import stats
from scipy.optimize import linear_sum_assignment

from boite import F_BANDES, MIDI_MIN

RHO2 = np.array([1.0, (2 / 3) ** 2, (1 / 6) ** 2])  # |correlation|^2 entre bins voisins, fenetre de Hann


# ---------------------------------------------------------------- donnees
def indices_bandes(freqs, midi_min=MIDI_MIN, n=F_BANDES):
    """Indices des bins de chaque demi-ton."""
    b = librosa.midi_to_hz(midi_min - 0.5 + np.arange(n + 1))
    return [np.flatnonzero((freqs >= b[i]) & (freqs < b[i + 1])) for i in range(n)]


def forme_gamma(M):
    """Forme alpha de la somme de M bins voisins d'un bruit blanc (Hann).

    alpha = moyenne^2 / variance. Sans correlation on aurait alpha = M ; la
    fenetre de Hann correle les bins voisins, donc alpha < M.
    """
    var = M + sum(2 * (M - j) * RHO2[j] for j in (1, 2) if M > j)
    return M**2 / var


def forme_notes(S, bandes, part=0.05):
    """Forme alpha pendant les notes : l'energie se concentre sur quelques bins.

    alpha = (somme p_i)^2 / somme_ij p_i p_j |rho_ij|^2, avec p le profil moyen
    de la bande sur ses trames les plus fortes. Un profil plat redonne forme_gamma.
    """
    out = []
    for b in bandes:
        e = S[b].sum(axis=0)
        p = S[b][:, e >= np.quantile(e, 1 - part)].mean(axis=1)
        d = np.abs(np.subtract.outer(np.arange(len(p)), np.arange(len(p))))
        R = np.where(d < 3, RHO2[np.minimum(d, 2)], 0.0)
        out.append(p.sum() ** 2 / (p @ R @ p))
    return np.array(out)


def bruit_sur_trames(S, bandes, trames):
    """eps[f] : energie moyenne du bruit dans chaque bande, sur des trames choisies.

    On prend la mediane sur les bins ET les trames : une note qui resonne encore,
    ou un petit bruit bref, n'en occupe qu'une partie, et la mediane l'ignore.
    Mediane d'une exponentielle = ln 2 fois sa moyenne.
    """
    return np.array([len(b) * np.median(S[b][:, trames]) / np.log(2) for b in bandes])


def bruit_par_bande(S, bandes, part=0.05):
    """eps[f] sans silence connu : bruit_sur_trames sur la part des trames les plus calmes."""
    E = S[np.concatenate(bandes)].sum(axis=0)
    calmes = E <= np.quantile(E, part)
    return bruit_sur_trames(S, bandes, calmes), calmes


# ---------------------------------------------------------------- IS-NMF
def _colonnes_simplexe(P, B, C, iters=60):
    """Resout -P/w^2 + B + C w + nu = 0 en w > 0, avec nu par colonne tel que
    chaque colonne de w soit de somme 1 (Newton monotone, en w puis en nu).

    On travaille avec mu = nu + min(B) : nu et B sont presque opposes, et leur
    difference calculee directement perdrait toute precision."""
    B = B - B.min(axis=0)
    mu = (P - B - C).max(axis=0)                  # garantit une somme >= 1
    for _ in range(iters):
        b = B + mu
        # depart a gauche de la racine : -P/w^2 + max(b, 0) + C w <= 0 y est vrai
        w = np.sqrt(P / (2 * np.maximum(b, 1e-60)))
        w = np.minimum(w, np.cbrt(P / (2 * np.maximum(C, 1e-60))))
        for _ in range(60):
            pas = (P / w**2 - b - C * w) / (2 * P / w**3 + C)
            w = w + pas
            if np.all(np.abs(pas) <= 1e-13 * w):
                break
        s = w.sum(axis=0)
        if np.all(np.abs(s - 1) < 1e-11):
            break
        mu = mu + (s - 1) / (1 / (2 * P / w**3 + C)).sum(axis=0)
    return w / w.sum(axis=0)


def objectif(V, W, H, eps, poids, l_h=0.0, l_w=0.0, l_vol=0.0, l_k=0.0, a=1e-3, b=1e-3, delta=1.0):
    R = V / (W @ H + eps)
    J = (poids * (R - np.log(R) - 1)).sum()
    J += l_h * np.log(1 + H / a).sum() + l_w * np.log(1 + W / b).sum()
    J += l_k * np.log(1 + H.mean(axis=1) / a).sum()
    if l_vol:
        J += l_vol * np.linalg.slogdet(W.T @ W + delta * np.eye(W.shape[1]))[1]
    return float(J)


def is_nmf_pen(V, K, eps, poids=1.0, l_h=0.0, l_w=0.0, l_vol=0.0, l_k=0.0, a=1e-3, b=1e-3,
               delta=1.0, niter=500, seed=0, init=None):
    """IS-NMF ponderee, avec bruit eps[f] fixe et penalites, colonnes de W de somme 1.

    J = somme poids[f] d_IS(V, WH + eps[f])
        + l_h somme log(1 + H/a) + l_w somme log(1 + W/b)     (parcimonie)
        + l_vol logdet(W'W + delta I)                         (volume)
        + l_k somme_k log(1 + moyenne_n(H[k]) / a)            (extinction de lignes)

    Chaque mise a jour minimise un majorant de J (majoration-minimisation) :
    J ne peut pas augmenter. La norme des colonnes est imposee DANS la mise a
    jour de W, sinon une penalite sur H serait annulee par un changement d'echelle.
    """
    F, N = V.shape
    eps = np.broadcast_to(np.asarray(eps, float).reshape(-1, 1), (F, 1))
    om = np.broadcast_to(np.asarray(poids, float).reshape(-1, 1), (F, 1))
    rng = np.random.default_rng(seed)
    if init is None:
        W = rng.gamma(1.0, size=(F, K)) + 0.1
        W /= W.sum(axis=0)
        H = (rng.random((K, N)) + 0.1) * V.mean(axis=0)
    else:
        W, H = init[0].copy(), init[1].copy()
    pen = dict(l_h=l_h, l_w=l_w, l_vol=l_vol, l_k=l_k, a=a, b=b, delta=delta)
    J = [objectif(V, W, H, eps, om, **pen)]
    for _ in range(niter):
        Vi = 1.0 / (W @ H + eps)
        pen_h = l_h / (a + H) + l_k / N / (a + H.mean(axis=1, keepdims=True))
        H = H * np.sqrt((W.T @ (om * V * Vi**2)) / (W.T @ (om * Vi) + pen_h))
        H = np.maximum(H, 1e-30)
        Vi = 1.0 / (W @ H + eps)
        P = W**2 * ((om * V * Vi**2) @ H.T)
        B = (om * Vi) @ H.T + l_w / (b + W)
        C = np.zeros_like(W)
        if l_vol:
            Y = np.linalg.inv(W.T @ W + delta * np.eye(K))     # tangente de logdet
            C = 2 * l_vol * (W @ np.abs(Y)) / W                # majorant separable de tr(Y W'W)
            B = B + 2 * l_vol * (W @ Y) - C * W
        W = np.maximum(_colonnes_simplexe(np.maximum(P, 1e-60), B, C), 1e-15)
        W /= W.sum(axis=0)
        J.append(objectif(V, W, H, eps, om, **pen))
    return W, H, np.array(J)


# ---------------------------------------------------------------- mesures
def matrice_melange(w_h, vh, poids=None):
    """P[k, j] : part moyenne du masque de Wiener de j vue par la composante k.

    w_h : (F, K) contributions W[:, k] * H[k, n] d'une trame. Autour d'un
    optimum, l'erreur sur log h est multipliee par (I - P) a chaque mise a jour
    multiplicative (exposant 1). P est stochastique quand eps = 0.
    """
    om = np.ones_like(vh) if poids is None else poids
    M = w_h / vh[:, None]                 # masques de Wiener
    Q = om[:, None] * M
    return (Q.T @ M) / Q.sum(axis=0)[:, None]


def lambda_min(W, H, eps, poids=None, seuil=1e-2, trames=None):
    """Plus petite valeur propre de P, trame par trame, sur les composantes
    actives (au moins `seuil` de l'energie W H + eps de la trame)."""
    F, N = W.shape[0], H.shape[1]
    eps = np.broadcast_to(np.asarray(eps, float).ravel(), (F,))
    trames = range(N) if trames is None else trames
    out = []
    for n in trames:
        act = H[:, n] >= seuil * (H[:, n].sum() + eps.sum())
        if act.sum() < 2:
            continue
        P = matrice_melange(W[:, act] * H[act, n], W @ H[:, n] + eps, poids)
        out.append(np.linalg.eigvals(P).real.min())
    return np.array(out)


def part_concave(V, Vh):
    """Part des cases ou d_IS(V, .) est concave en Vh, c.-a-d. Vh > 2 V."""
    return float((Vh > 2 * V).mean())


def apparier(W, Wref):
    """Cosinus des colonnes de W avec celles de Wref, meilleure affectation."""
    n = lambda A: A / np.linalg.norm(A, axis=0)
    c = n(Wref).T @ n(W)
    i, j = linear_sum_assignment(-c)
    return c[i, j], j


def ks_gamma(V, Vh, alpha):
    """Statistique KS de V/Vh contre la loi gamma de forme alpha[f], moyenne 1."""
    alpha = np.broadcast_to(np.asarray(alpha, float).reshape(-1, 1), V.shape)
    u = stats.gamma.cdf(V / Vh, alpha, scale=1 / alpha)
    return float(stats.kstest(u.ravel(), "uniform").statistic)
