"""Decomposition a K=18, balayage de K avec le critere KS, figures.

usage : python analyse.py petit_navire.wav dossier_sortie
"""
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from donnees import enregistrement
from boite import (F_BANDES, MIDI_MIN, bandes_demi_tons, ks, meilleur,
                   nom_note, spectrogramme)

K_LAMELLES = 18
GRILLE = [2, 4, 6, 8, 9, 10, 11, 12, 13, 14] + list(range(15, 31))


def _un_k(args):
    V, K = args
    W, H, cout = meilleur(V, K)
    return ks(V, W, H), float(cout[-1])


def main(wav, sortie):
    sortie = Path(sortie)
    sortie.mkdir(parents=True, exist_ok=True)
    S, freqs, sr = spectrogramme(wav)
    versions = {m: bandes_demi_tons(S, freqs, m)[0] for m in ("bin", "somme")}
    res = {}
    with ProcessPoolExecutor() as ex:
        for mode, V in versions.items():
            r = list(ex.map(_un_k, [(V, K) for K in GRILLE]))
            res[mode] = {"K": GRILLE, "KS": [a for a, _ in r], "IS": [b for _, b in r]}
            print(mode, "K minimisant KS :", GRILLE[int(np.argmin(res[mode]["KS"]))])
    V = versions["bin"]
    W, H, _ = meilleur(V, K_LAMELLES)
    ordre = np.argsort(W.argmax(axis=0))
    W, H = W[:, ordre], H[ordre]
    res["composantes_K18"] = [
        {"note": nom_note(int(MIDI_MIN + W[:, k].argmax())),
         "purete": float(W[:, k].max()), "part_energie": float(H[k].sum() / H.sum())}
        for k in range(K_LAMELLES)]
    (sortie / "resultats.json").write_text(json.dumps(res, indent=1, ensure_ascii=False))

    notes = [nom_note(MIDI_MIN + i) for i in range(F_BANDES)]
    ext = [0, V.shape[1] * 1024 / sr, -0.5, F_BANDES - 0.5]
    fig, ax = plt.subplots(3, 1, figsize=(10, 14), gridspec_kw={"height_ratios": [1.2, 1.4, 1]})
    im = ax[0].imshow(10 * np.log10(V + 1e-6), origin="lower", aspect="auto", extent=ext,
                      vmin=-45, vmax=15, cmap="magma")
    ax[0].set(title="V : 32 demi-tons (dB)", xlabel="temps (s)", yticks=range(0, 32, 2))
    ax[0].set_yticklabels(notes[::2])
    fig.colorbar(im, ax=ax[0])
    im = ax[1].imshow(W, origin="lower", aspect="auto", vmin=0, vmax=1, cmap="magma")
    ax[1].set(title="W : chaque colonne est de somme 1 (K = 18)", xlabel="composante",
              yticks=range(32), xticks=range(18))
    ax[1].set_yticklabels(notes, fontsize=7)
    fig.colorbar(im, ax=ax[1])
    ext[2:] = [-0.5, K_LAMELLES - 0.5]
    im = ax[2].imshow(10 * np.log10(H + 1e-6), origin="lower", aspect="auto", extent=ext,
                      vmin=-45, vmax=15, cmap="magma")
    ax[2].set(title="H : activations (dB)", xlabel="temps (s)", ylabel="composante")
    fig.colorbar(im, ax=ax[2])
    fig.tight_layout()
    fig.savefig(sortie / "nmf_K18.png", dpi=100)

    fig, ax = plt.subplots(figsize=(8, 4.5))
    for mode, lab in (("bin", "un bin par demi-ton"), ("somme", "somme des bins du demi-ton")):
        ax.plot(res[mode]["K"], res[mode]["KS"], "o-", ms=4, label=lab)
    ax.axvline(K_LAMELLES, color="gray", ls="--", label="18 lamelles comptées")
    ax.set(xlabel="K", ylabel="statistique KS", title="Critère de Kolmogorov-Smirnov")
    ax.legend()
    fig.tight_layout()
    fig.savefig(sortie / "ks_vs_K.png", dpi=110)


if __name__ == "__main__":
    main(enregistrement(sys.argv[1]), sys.argv[2])
