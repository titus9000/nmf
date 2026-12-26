"""W est-il identifiable ? Condition « sufficiently scattered » (SSC) sur H.

Si V = W H exactement, si rang(W) = K, si les colonnes de W sont de somme 1 et si
H verifie la SSC, alors la NMF de volume minimal redonne (W, H), a l'ordre pres
(Fu et al. 2018 ; Leplat, Gillis, Ang 2020). Verification : Gillis et Luce,
arXiv 2402.06019.
"""
import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import numpy as np
from scipy.optimize import linprog


def seuiller(H, seuil):
    """Colonnes de somme 1, puis zero sous `seuil` : en pratique aucun h n'est exactement nul.
    Les trames sans aucune lamelle sont retirees."""
    H = H[:, H.sum(axis=0) > 0]
    h = H / H.sum(axis=0)
    h = np.where(h < seuil, 0, h)
    return h / h.sum(axis=0)


def purete(H, bruit=0.0):
    """Pour chaque composante, sa plus grande part dans une trame. 1 : une trame ou elle est
    seule. Si c'est vrai pour toutes, H est separable, ce qui implique la SSC."""
    return (H / (H.sum(axis=0) + bruit)).max(axis=1)


def condition_necessaire(h):
    """NC-SSC : e - e_i est dans le cone des colonnes de h, pour chaque i."""
    K = len(h)
    return np.array([linprog(np.zeros(h.shape[1]), A_eq=h, b_eq=np.ones(K) - np.eye(K)[i], method="highs").status == 0
                     for i in range(K)])


def contre_exemple(h, essais=200, seed=0):
    """Cherche x, e'x = 1, h'x >= 0, avec ||x|| > 1 : un tel x prouve que la SSC est fausse.

    Maximiser une norme sur un polyedre : programmes lineaires successifs, depuis
    beaucoup de departs. Ne rien trouver n'est PAS une preuve ; voir `certifier`."""
    K, rng = len(h), np.random.default_rng(seed)
    best, xb = 0, None
    for _ in range(essais):
        c = rng.standard_normal(K)
        for _ in range(50):
            r = linprog(-c, A_ub=-h.T, b_ub=np.zeros(h.shape[1]), A_eq=np.ones((1, K)), b_eq=[1], bounds=(-1, 1), method="highs")
            if np.linalg.norm(r.x - c) < 1e-9:
                break
            c = r.x
        if np.linalg.norm(c) > best:
            best, xb = np.linalg.norm(c), c
    return best, xb


def reduire(h):
    """Ne garde que les colonnes utiles au cone : retire celles que les autres engendrent."""
    h = np.unique(np.round(h, 12), axis=1)
    garde = list(range(h.shape[1]))
    for j in list(garde):
        autres = [i for i in garde if i != j]
        if linprog(np.zeros(len(autres)), A_eq=h[:, autres], b_eq=h[:, j], method="highs").status == 0:
            garde = autres
    return h[:, garde]


def certifier(h, limite=60):
    """Optimum global de max ||x||^2 (solveur SCIP). Renvoie (valeur, borne superieure)."""
    from pyscipopt import Model, quicksum
    m, K = Model(), len(h)
    m.hideOutput()
    m.setParam("limits/time", limite)
    x = [m.addVar(lb=-1, ub=1) for _ in range(K)]
    z = m.addVar(lb=0, ub=K)
    m.addCons(quicksum(x) == 1)
    for col in h.T:
        m.addCons(quicksum(float(a) * v for a, v in zip(col, x) if a > 0) >= 0)
    m.addCons(z <= quicksum(v * v for v in x))
    m.setObjective(z, "maximize")
    m.optimize()
    return m.getPrimalbound() ** 0.5, m.getDualbound() ** 0.5


def examiner(a):
    """(nom, H, seuil) -> resume de toutes les verifications."""
    nom, H, seuil = a
    h = seuiller(H, seuil)
    nc = condition_necessaire(h)
    hr = reduire(h)
    pire, x = contre_exemple(hr, 30)
    val, borne = certifier(hr, 40)
    return dict(nom=nom, seuil=seuil, necessaire=nc, rayons=hr.shape[1], pire=pire, x=x, valeur=val, borne=borne)


def cos_apparies(W, Wref):
    """Cosinus entre colonnes, apres le meilleur appariement."""
    from scipy.optimize import linear_sum_assignment
    G = (W / np.linalg.norm(W, axis=0)).T @ (Wref / np.linalg.norm(Wref, axis=0))
    i, j = linear_sum_assignment(-G)
    c = np.zeros(Wref.shape[1])
    c[j] = G[i, j]
    return c


def is_nmf(V, K, l_vol=0.0, n_iter=1000, seed=0, delta=1e-2, eps=0.0, support=None, H0=None):
    """IS-NMF par mises a jour multiplicatives, colonnes de W de somme 1.

    Avec l_vol > 0, ajoute l_vol * N * log det(W'W + delta I) (volume du simplexe).
    `support` (K, N, booleen) : la ou une lamelle ne peut pas sonner, H reste nul.
    Le gradient de cette penalite est separe en parties positive et negative : la
    decroissance du cout n'est pas garantie, on verifie donc le resultat final."""
    F, N = V.shape
    rng = np.random.default_rng(seed)
    W = rng.gamma(2, 1, (F, K)); W /= W.sum(0)
    H = rng.gamma(2, 1, (K, N)) * V.sum(0) / K / 2
    if H0 is not None:
        # depart donne par la partition : niveau total de chaque trame, W appris seul d'abord
        H = np.maximum(H0, 1e-4 * H0.max()) * (V.sum() / H0.sum())
        W = np.full((F, K), 1 / F)
    if support is not None:
        H = H * support
    if H0 is not None:
        for _ in range(100):
            R = W @ H + eps
            W = np.maximum(W * np.sqrt(((V / R**2) @ H.T) / ((1 / R) @ H.T)), 1e-12)
    for _ in range(n_iter):
        R = W @ H + eps
        H *= np.sqrt((W.T @ (V / R**2)) / (W.T @ (1 / R)))
        R = W @ H + eps
        num, den = (V / R**2) @ H.T, (1 / R) @ H.T
        if l_vol:
            Y = np.linalg.inv(W.T @ W + delta * np.eye(K))
            num += 2 * l_vol * N * W @ np.maximum(-Y, 0)
            den += 2 * l_vol * N * W @ np.maximum(Y, 0)
        W *= np.sqrt(num / den)
        W = np.maximum(W, 1e-12)
        s = W.sum(0); W /= s; H = np.maximum(H * s[:, None], 1e-15)
        if support is not None:
            H = H * support
    R = W @ H + eps
    return W, H, float(np.mean(V / R - np.log(V / R) - 1))


def essai(a):
    """(cle, V, K, l_vol, n_iter, seed, Wref, eps, support, H0) -> (cle, seed, cout, cosinus)"""
    cle, V, K, l_vol, n_iter, seed, Wref, eps, support, H0 = a
    W, H, c = is_nmf(V, K, l_vol, n_iter, seed, eps=eps, support=support, H0=H0)
    return cle, seed, c, cos_apparies(W, Wref)


def support_partition(instants, notes, K, N, dt, avant=0.12, duree=3.0, gigue=0.0, seed=0):
    """Ce que donnerait la photo ou la video : quelle lamelle, a quel instant.

    `gigue` : erreur de datation (s), uniforme. La fenetre de 186 ms etale chaque
    attaque, d'ou la marge `avant` ; `duree` est la resonance maximale supposee."""
    M, rng = np.zeros((K, N), bool), np.random.default_rng(seed)
    for t, k in zip(instants, notes):
        t = t + rng.uniform(-gigue, gigue)
        M[k, max(0, int((t - avant) / dt)):int((t + duree) / dt)] = True
    return M


def activations_partition(instants, notes, K, N, dt, tau=0.3, gigue=0.0, seed=0):
    """Point de depart pour H : une decroissance exponentielle par pincement, meme
    amplitude et meme amortissement partout. La partition ne dit rien de plus."""
    H, rng, t = np.zeros((K, N)), np.random.default_rng(seed), np.arange(N) * dt
    for t0, k in zip(instants, notes):
        t0 = t0 + rng.uniform(-gigue, gigue)
        H[k] += np.where(t >= t0 - dt, np.exp(-np.maximum(t - t0, 0) / tau), 0)
    return H


def activations_physiques(R, N, sr, saut=1024, fenetre=8192):
    """Energie de chaque lamelle vue par la STFT, d'apres les pincements et amortissements
    de `source_filtre.Resonances`. Ces activations ne viennent pas d'une NMF."""
    FS, H = 16000, np.zeros((len(R.f), N))
    w = np.hanning(int(fenetre / sr * FS)) ** 2
    w /= w.sum()
    centres = (np.arange(N) * saut / sr * FS).astype(int)
    for k in range(len(R.f)):
        e = np.zeros(centres[-1] + FS)
        for (i, q), c in R.c.items():
            if q == k:
                a, b = R.n[i], min(R.fin(i, k), len(e))
                e[a:b] += (c @ c) / 2 * np.exp(-2 * np.arange(b - a) / FS / R.tau[k])
        H[k] = np.convolve(e, w, "same")[centres]
    return H


def spectres_simules(W, demitons, ref):
    """Spectres « vrais » de la simulation : colonne de W quand la note y est, sinon la
    colonne `ref` decalee du bon nombre de demi-tons."""
    W, pics = W / W.sum(0), W.argmax(0)
    cols = []
    for b in demitons:
        j = np.flatnonzero(pics == b)
        if len(j):
            cols.append(W[:, j[0]])
        else:
            z, d = np.full(len(W), 1e-5), b - pics[ref]
            q = np.arange(max(0, d), min(len(W), len(W) + d))
            z[q] = np.maximum(z[q], W[q - d, ref])
            cols.append(z / z.sum())
    return np.array(cols).T
