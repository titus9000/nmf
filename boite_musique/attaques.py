"""Attaque et resonance : un spectre de plus par lamelle, ou une attaque commune.

Modele : Vh = W_r H_r + W_a H_a + eps[f]. W_r, H_r : resonance, comme avant.
H_a est nul loin des attaques. Deux variantes : une colonne de W_a par lamelle,
ou une seule colonne pour toute la boite.
"""
import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
from concurrent.futures import ProcessPoolExecutor

import librosa
import numpy as np
from scipy.ndimage import median_filter
from scipy.signal import find_peaks

import conditionnement as C
from boite import F_BANDES, HOP, MIDI_MIN

HAUT = 3             # bandes d'une demi-octave ajoutees au-dessus de 2,5 kHz (jusqu'a 7 kHz)
SAUT_FIN = 256       # trames courtes, pour dater les attaques
LARGEUR = 3          # une attaque touche les trames de date +- LARGEUR (fenetre : 8 sauts)


def bandes_etendues(freqs, haut=HAUT):
    """Les 32 demi-tons, puis `haut` bandes d'une demi-octave (2,5 a 7 kHz)."""
    b = librosa.midi_to_hz(MIDI_MIN - 0.5 + F_BANDES + 6 * np.arange(haut + 1))
    return C.indices_bandes(freqs) + [np.flatnonzero((freqs >= b[i]) & (freqs < b[i + 1]))
                                      for i in range(haut)]


def reduire(S, bandes):
    return np.array([S[b].sum(axis=0) for b in bandes])


def spectrogramme_fin(y, sr, n_fft=2048):
    S = np.abs(librosa.stft(y, n_fft=n_fft, hop_length=SAUT_FIN)) ** 2
    return S, librosa.fft_frequencies(sr=sr, n_fft=n_fft)


def dater(W, H, Sc, fc, purete=0.6, part_min=2e-3, plage=20):
    """Attaques (trame fine, composante). H dit quelle lamelle, la trame courte dit quand.

    On garde les hausses de H[k] d'au moins 8 dB, a moins de `plage` dB du maximum."""
    r = HOP // SAUT_FIN
    midi, part = MIDI_MIN + W[:F_BANDES].argmax(axis=0), H.sum(axis=1) / H.sum()
    out = []
    for k in range(H.shape[0]):
        if W[:, k].max() < purete or part[k] < part_min:
            continue
        a = 10 * np.log10(H[k] + 1e-6)
        d = np.r_[np.zeros(4), a[4:] - a[:-4]]
        f0 = librosa.midi_to_hz(midi[k])
        env = 10 * np.log10(Sc[(fc > f0 * 0.94) & (fc < f0 * 1.06)].sum(axis=0) + 1e-9)
        for q in find_peaks(d, height=8, distance=6)[0]:
            z = env[max(0, r * q - 20):r * q + 16]
            if len(z) < 20 or a[q:q + 4].max() <= a.max() - plage:
                continue
            g = z[3:] - z[:-3]
            out.append((max(0, r * q - 20) + int(g.argmax()) + 2, k))
    return sorted(out)


def masque_attaques(dates, K, N, commun=False, decalage=None):
    """Trames ou l'attaque a le droit d'etre non nulle : (K, N), ou (1, N) si commune.

    decalage : un entier par composante (rotation des dates), pour le temoin."""
    r = HOP // SAUT_FIN
    M = np.zeros((K, N), bool)
    for t, k in dates:
        c = int(round(t / r))
        M[k, max(0, c - LARGEUR):c + LARGEUR + 1] = True
    if decalage is not None:
        M = np.array([np.roll(m, s) for m, s in zip(M, decalage)])
    return M.any(axis=0, keepdims=True) if commun else M


def is_nmf_zeros(V, W, H, eps, vues=None, niter=500, epsrel=1e-12):
    """IS-NMF (majoration-minimisation) qui garde les zeros de H.

    vues : cases utilisees (booleen F x N) ; les autres servent de test."""
    e = np.broadcast_to(np.asarray(eps, float).reshape(-1, 1), (V.shape[0], 1))
    O = np.ones_like(V) if vues is None else vues.astype(float)
    W, H, J = W.copy(), H.copy(), []
    zero = H == 0
    for _ in range(niter):
        Vi = O / (W @ H + e)
        H *= np.sqrt((W.T @ (V * Vi**2)) / np.maximum(W.T @ Vi, 1e-300))
        H = np.where(zero, 0, np.maximum(H, 1e-30))
        Vi = O / (W @ H + e)
        W *= np.sqrt(((V * Vi**2) @ H.T) / np.maximum(Vi @ H.T, 1e-300))
        W = np.maximum(W, epsrel)
        s = W.sum(axis=0)
        W, H = W / s, H * s[:, None]
        R = V / (W @ H + e)
        J.append(float((O * (R - np.log(R) - 1)).sum()))
    return W, H, np.array(J)


def ajuster(V, eps, W0, H0, masque=None, libres=0, vues=None, seed=0, niter=500):
    """Part de (W0, H0), ajoute les colonnes d'attaque et/ou des colonnes libres."""
    rng = np.random.default_rng(seed)
    F, N = V.shape
    M = np.zeros((0, N), bool) if masque is None else masque
    M = np.vstack([M, np.ones((libres, N), bool)])
    W = np.hstack([W0, rng.gamma(1.0, size=(F, len(M))) + 0.1])
    W /= W.sum(axis=0)
    H = np.vstack([H0, 0.1 * M * (rng.random((len(M), N)) + 0.1) * V.mean(axis=0)])
    return is_nmf_zeros(V, W, H, eps, vues, niter)


def divergence(V, Vh):
    R = V / Vh
    return R - np.log(R) - 1


def activer(V, W, eps, permis, niter=200, seed=0):
    """W fixe : ajuste H seul, nul la ou `permis` est faux."""
    e = np.asarray(eps, float).reshape(-1, 1)
    H = (np.random.default_rng(seed).random(permis.shape) + 0.1) * V.mean(axis=0) * permis
    for _ in range(niter):
        Vi = 1 / (W @ H + e)
        H *= np.sqrt((W.T @ (V * Vi**2)) / (W.T @ Vi))
        H = np.where(permis, np.maximum(H, 1e-30), 0)
    return H


def valider(tache):
    """Apprend W sur les trames `app`, puis n'ajuste que H sur les autres.

    Renvoie la divergence case par case et W."""
    V, eps, W0, H0, masque, libres, seed, app = tache
    K, N = H0.shape
    M = np.zeros((0, N), bool) if masque is None else masque
    W, H, _ = ajuster(V[:, app], eps, W0, H0[:, app], M[:, app], libres, seed=seed)
    permis = np.vstack([np.ones((K, N), bool), M, np.ones((libres, N), bool)])
    Vh = np.empty_like(V)
    e = np.asarray(eps).reshape(-1, 1)
    Vh[:, app] = W @ H + e
    Vh[:, ~app] = W @ activer(V[:, ~app], W, eps, permis[:, ~app], seed=seed) + e
    return divergence(V, Vh), W


def lancer(fonction, taches, processus=4):
    with ProcessPoolExecutor(processus) as ex:
        return list(ex.map(fonction, taches))


# ---------------------------------------------------------------- mesures sans NMF
DEMI_TONS = librosa.midi_to_hz(67.5 + np.arange(50))        # 403 Hz a 6,8 kHz


def spectre_ajoute(Sc, fc, dates, retard, duree=3, avant=(10, 5)):
    """Energie ajoutee par une attaque, par demi-ton : spectre `retard` trames fines
    apres la date, moins celui d'avant. Mediane sur les attaques, rapportee a
    l'energie moyenne de la note entre 415 Hz et 2,5 kHz."""
    q = [(fc >= a) & (fc < b) for a, b in zip(DEMI_TONS[:-1], DEMI_TONS[1:])]
    grave = (fc > 415) & (fc < 2500)
    out = []
    for t in dates:
        z = Sc[:, t + retard:t + retard + duree].mean(axis=1) - Sc[:, t - avant[0]:t - avant[1]].mean(axis=1)
        out.append([z[m].mean() if m.any() else np.nan for m in q] / Sc[grave, t + 4:t + 30].mean())
    return np.median(out, axis=0)


def haut_sur_grave(s):
    """dB : energie ajoutee au-dessus de 2,5 kHz / en dessous."""
    s, h = np.maximum(np.nan_to_num(s), 0), DEMI_TONS[:-1] > 2480
    return 10 * np.log10((s[h].sum() + 1e-12) / (s[~h].sum() + 1e-12))


def note_synthetique(f0, sr, n=12, tau=0.15, seed=0):
    """n sinusoides amorties qui demarrent d'un coup : aucune attaque propre.

    Un depart brusque etale deja le spectre ; c'est le temoin de spectre_ajoute."""
    rng, L = np.random.default_rng(seed), int(1.2 * sr)
    x, dates, t = np.zeros(L * n), [], np.arange(int(0.85 * sr)) / sr
    for i in range(n):
        i0 = i * L + int(0.3 * sr) + int(rng.integers(SAUT_FIN))
        x[i0:i0 + len(t)] += np.exp(-t / tau) * np.sin(2 * np.pi * f0 * t + rng.uniform(0, 2 * np.pi))
        dates.append(round(i0 / SAUT_FIN))
    return x, dates


# ---------------------------------------------------------------- son de l'attaque
def separer(son, sr, W, H, niter=60, n_fft=2048, lisse=0):
    """Derniere colonne = attaque. Reapprend W sur 1025 frequences et des trames
    courtes, en partant des activations grossieres, puis filtre de Wiener.

    lisse : largeur (en frequences) d'un filtre median applique au spectre de
    l'attaque a chaque iteration. Un bruit de pincement n'a pas de raies fines :
    les raies vont alors aux resonances.

    Renvoie (son de l'attaque, son des resonances, W fin, H fin, frequences)."""
    X = librosa.stft(son, n_fft=n_fft, hop_length=SAUT_FIN)
    P = np.abs(X).astype(np.float32) ** 2
    g = P.mean()
    P /= g
    N = P.shape[1]
    calmes = np.argsort(P.sum(axis=0))[:int(0.02 * N)]
    e = (np.median(P[:, calmes], axis=1) / np.log(2) + 1e-12).astype(np.float32)[:, None]
    x = np.arange(N) * SAUT_FIN / HOP
    H = np.array([np.exp(np.interp(x, np.arange(H.shape[1]), np.log(h + 1e-6))) for h in H], np.float32)
    W = np.repeat(P.mean(axis=1, keepdims=True), len(H), axis=1)
    for i in range(niter):
        Vi = 1 / (W @ H + e)
        W = np.maximum(W * np.sqrt(((P * Vi**2) @ H.T) / (Vi @ H.T)), 1e-12)
        if lisse:
            W[:, -1] = median_filter(W[:, -1], lisse)
        if i >= 15:                                      # H d'abord fixe, le temps d'apprendre W
            Vi = 1 / (W @ H + e)
            H = np.maximum(H * np.sqrt((W.T @ (P * Vi**2)) / (W.T @ Vi)), 1e-12)
        s = W.sum(axis=0)
        W, H = W / s, H * s[:, None]
    Vh = W @ H + e
    rec = lambda G: librosa.istft(X * G, hop_length=SAUT_FIN, n_fft=n_fft, length=len(son))
    return rec(W[:, -1:] @ H[-1:] / Vh), rec(W[:, :-1] @ H[:-1] / Vh), W, H, librosa.fft_frequencies(sr=sr, n_fft=n_fft)
