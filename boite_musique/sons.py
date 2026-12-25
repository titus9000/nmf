"""Extrait un son par note apprise, pour la page de demo.

1. IS-NMF basse resolution (32 demi-tons, K=18) -> activations H.
2. H fixe, IS-NMF sur le spectrogramme complet  -> spectres detailles.
3. Pour chaque note, deux versions :
   - "extrait" : filtre de Wiener applique a la meilleure attaque du morceau ;
   - "modele"  : partiels lus dans le spectre appris, decroissance lue dans H.

usage : python sons.py enregistrement.wav ../docs
"""
import json
import sys
from pathlib import Path

import librosa
import numpy as np
import soundfile as sf
from scipy.signal import find_peaks

from donnees import enregistrement
from boite import (HOP, MIDI_MIN, N_FFT, bandes_demi_tons, meilleur, nom_note,
                   spectrogramme)

DUREE = 1.6  # s
PURETE_MIN = 0.9
NIVEAU_MIN = 0.002  # part minimale de l'energie : ecarte les fuites entre demi-tons


def spectres_detailles(S, H, niter=100):
    P = S + 1e-9
    W = np.repeat(P.mean(axis=1, keepdims=True), len(H), axis=1) / len(H) / H.mean(axis=1)
    for _ in range(niter):
        Vi = 1.0 / (W @ H)
        W *= ((P * Vi**2) @ H.T) / (Vi @ H.T)
    return W


def decroissance(a_db, attaques, dt):
    """Pente mediane (dB/s, negative) des activations apres les attaques fortes."""
    n0, n1 = int(0.08 / dt), int(0.45 / dt)
    pentes = []
    for q in attaques:
        seg = a_db[q + n0:q + n1]
        if len(seg) == n1 - n0:
            p = np.polyfit(np.arange(len(seg)) * dt, seg, 1)[0]
            if p < -5:
                pentes.append(p)
    return float(np.median(pentes)) if pentes else -40.0


def main(wav, docs):
    docs = Path(docs)
    y, sr = librosa.load(wav, sr=None, mono=True)
    S, freqs, _ = spectrogramme(wav)
    V, _ = bandes_demi_tons(S, freqs)
    Wb, H, _ = meilleur(V, 18)
    W = spectres_detailles(S, H)
    Vh = W @ H
    X = librosa.stft(y, n_fft=N_FFT, hop_length=HOP)
    dt = HOP / sr
    part = H.sum(axis=1) / H.sum()
    t = np.arange(int(DUREE * sr)) / sr
    infos = []
    for k in np.argsort(Wb.argmax(axis=0)):
        if Wb[:, k].max() < PURETE_MIN or part[k] < NIVEAU_MIN:
            continue
        midi = int(MIDI_MIN + Wb[:, k].argmax())
        nom = f"n{midi}"
        a = 10 * np.log10(H[k] + 1e-9)
        d = np.r_[np.zeros(4), a[4:] - a[:-4]]
        att, _ = find_peaks(d, height=8, distance=6)
        apres = np.array([a[q:q + 6].max() for q in att])
        fortes = att[apres > np.percentile(apres, 50)]
        pente = decroissance(a, fortes, dt)

        # --- extrait : Wiener, sans ce qui est sous le fondamental (moteur, bois)
        f0 = librosa.midi_to_hz(midi)
        M = W[:, [k]] * H[[k]] / Vh
        M[freqs < 0.9 * f0] = 0
        z = librosa.istft(M * X, hop_length=HOP, n_fft=N_FFT, length=len(y))
        masque_f = (freqs >= f0 * 2**(-1 / 24)) & (freqs < f0 * 2**(1 / 24))
        purete = M[masque_f].mean(axis=0)
        score = []
        for q in fortes:
            suiv = att[att > q + 6]
            libre = ((suiv[0] if len(suiv) else len(a)) - q) * dt
            score.append(a[q:q + 6].max() + 12 * min(libre, 1.0) + 20 * purete[q:q + 20].mean())
        q = fortes[int(np.argmax(score))]
        suiv = att[att > q + 6]
        libre = min(((suiv[0] if len(suiv) else len(a)) - q) * dt, DUREE)
        # attaque precise : plus forte hausse de l'enveloppe
        i0 = max(0, int((q - 5) * HOP))
        env = np.sqrt(np.convolve(z[i0:i0 + 14 * HOP]**2, np.ones(441) / 441, "same"))
        pic = int(env.argmax())
        i1 = i0 + int(np.argmax(env[:pic + 1] > 0.35 * env[pic]))
        x = z[i1:i1 + len(t)].copy()
        x = np.pad(x, (0, len(t) - len(x)))
        fin = int(max(0.35, libre - 0.08) * sr)
        fondu = np.ones(len(t))
        fondu[fin:] = np.exp(-(t[fin:] - t[min(fin, len(t) - 1)]) / 0.05)
        x *= fondu * np.minimum(1, t / 0.002)
        x *= np.minimum(1, (DUREE - t) / 0.05)

        # --- modele : partiels de W proches d'un multiple de f0
        i = np.flatnonzero(masque_f)
        ref = i[W[i, k].argmax()]
        L = np.log(W[ref - 1:ref + 2, k])
        f_est = (ref + 0.5 * (L[0] - L[2]) / (L[0] - 2 * L[1] + L[2])) * sr / N_FFT
        partiels = [(float(f_est), 1.0)]
        for h in (2, 3, 4):
            j = np.flatnonzero(abs(freqs - h * f_est) < 0.02 * h * f_est)
            if len(j) and h * f_est < 12000:
                amp = float(np.sqrt(W[j, k].max() / W[ref, k]))
                partiels.append((h * float(f_est), min(amp, 0.35)))
        tau = pente / 20 * np.log(10)  # amplitude ~ exp(tau t)
        m = sum(A * np.exp(tau * (1 + 0.8 * n) * t) * np.sin(2 * np.pi * f * t)
                for n, (f, A) in enumerate(partiels))
        m *= np.minimum(1, t / 0.002) * np.minimum(1, (DUREE - t) / 0.05)

        for suff, s in (("extrait", x), ("modele", m)):
            # meme energie sur les 300 premieres ms pour toutes les notes
            s = s * 0.12 / np.sqrt(np.mean(s[:int(0.3 * sr)]**2))
            s = s / max(1, abs(s).max() / 0.95)
            sf.write(docs / "sons" / f"{nom}_{suff}.mp3", s, sr)
        infos.append({"midi": midi, "nom": nom_note(midi), "f0": round(float(f_est), 1),
                      "decroissance_dB_s": round(pente, 1), "attaque_s": round(i1 / sr, 2),
                      "libre_s": round(float(libre), 2), "purete": round(float(purete[q:q + 20].mean()), 2),
                      "partiels": [(round(f, 1), round(A, 3)) for f, A in partiels]})
        print(infos[-1])
    (docs / "notes.json").write_text(json.dumps(infos, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main(enregistrement(sys.argv[1]), sys.argv[2])
