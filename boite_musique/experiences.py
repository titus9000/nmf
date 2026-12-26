"""Experiences sur le conditionnement, lancees en parallele depuis le notebook."""
import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
from concurrent.futures import ProcessPoolExecutor

import numpy as np

import conditionnement as C


def _un(args):
    V, K, eps, kw = args
    return C.is_nmf_pen(V, K, eps, **kw)


def lancer(taches, processus=4):
    """taches : liste de (V, K, eps, options de is_nmf_pen)."""
    with ProcessPoolExecutor(processus) as ex:
        return list(ex.map(_un, taches))


def stabilite(solutions):
    """Cosinus median entre colonnes appariees, pour chaque paire d'initialisations.

    Seules comptent les colonnes qui portent au moins 0,1 % de l'energie."""
    out = []
    for i in range(len(solutions)):
        for j in range(i):
            (Wi, Hi, _), (Wj, Hj, _) = solutions[i], solutions[j]
            A = Wi[:, Hi.sum(1) > 1e-3 * Hi.sum()]
            B = Wj[:, Hj.sum(1) > 1e-3 * Hj.sum()]
            c, _ = C.apparier(A, B)
            # une colonne sans partenaire compte pour 0
            out.append(c.sum() / max(A.shape[1], B.shape[1]))
    return np.array(out)


def resume(V, sols, eps, poids=None):
    """Mesures de conditionnement d'un groupe d'initialisations."""
    W, H, J = min(sols, key=lambda s: s[2][-1])
    e = np.broadcast_to(np.asarray(eps, float).reshape(-1, 1), (V.shape[0], 1))
    lam = C.lambda_min(W, H, eps, poids, trames=range(0, V.shape[1], 5))
    st = stabilite(sols)
    fins = np.array([s[2][-1] for s in sols])
    return dict(concave=C.part_concave(V, W @ H + e), lam_med=float(np.median(lam)),
                lam_q10=float(np.quantile(lam, 0.1)), stab=float(st.mean()),
                dispersion=float(fins.std() / fins.mean()),
                nettes=int(((W.max(0) >= 0.9) & (H.sum(1) >= 2e-3 * H.sum())).sum()))
