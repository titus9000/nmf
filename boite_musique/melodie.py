"""Comparaison des activations H a la partition de « Il etait un petit navire ».

Melodie traditionnelle, relue dans le MIDI de flutetunes.com (id=855, sol majeur).
Un couplet = 28 temps ; notes (debut en temps, midi).
"""
import librosa
import numpy as np

_TXT = """B4@.5 B4@1 B4@1.5 D4@2 B4@3 C5@4 B4@4.5 B4@5 A4@6 A4@6.5 A4@7 A4@7.5 D4@8 A4@9
B4@10 A4@10.5 A4@11 G4@12 B4@12.5 B4@13 B4@13.5 B4@14 B4@15 B4@16 D5@16.5 C5@17 B4@17.5
A4@18 A4@18.5 A4@19 A4@19.5 A4@20 A4@21 A4@22 C5@22.5 B4@23 A4@23.5 G4@24 D4@24.5 G4@25
B4@25.5 D5@26"""
COUPLET = [(float(b), int(librosa.note_to_midi(n)))
           for n, b in (x.split("@") for x in _TXT.split())]
TEMPS_COUPLET = 28.0
TRANSPOSITION = 25  # sol4 (partition) -> sol#6 (boite)


# Fin du couplet, 9 notes : la-do-si-la-sol-re-sol-si-re dans la partition
PHRASE_FINALE = [(b, m) for b, m in COUPLET if b >= 22]


def attaques(H, midis, voix, retard=3):
    """Hausse (dB) de chaque note de la voix du haut, une ligne par note."""
    A = np.zeros((len(voix), H.shape[1]))
    for i, m in enumerate(voix):
        ks_ = [k for k, mk in enumerate(midis) if mk == m]
        a = 10 * np.log10(H[ks_].sum(axis=0) + 1e-9)
        a = np.maximum(a, a.max() - 30)
        A[i, retard:] = np.maximum(0, a[retard:] - a[:-retard])
    return A / 30


def chercher(A, voix, notes, dt, tempos=np.arange(0.42, 0.56, 0.01), tol=3, seuil=0.1,
             transposition=TRANSPOSITION):
    """Fait glisser une phrase, a tempo constant, sur les attaques.

    Renvoie, pour chaque instant de depart, la meilleure proportion de notes
    retrouvees (bonne lamelle, a +-tol trames) sur les tempos testes, et ce tempo.
    """
    from scipy.ndimage import maximum_filter1d
    B = maximum_filter1d(A, 2 * tol + 1, axis=1) > seuil
    b0 = notes[0][0]
    N = B.shape[1]
    score, tempo = np.zeros(N), np.zeros(N)
    for T in tempos:
        s, n_ok = np.zeros(N), np.zeros(N)
        for b, m in notes:
            j = int(round((b - b0) * T / dt))
            if m + transposition in voix:
                s[:N - j] += B[voix.index(m + transposition), j:]
        s /= len(notes)
        mieux = s > score
        score[mieux], tempo[mieux] = s[mieux], T
    return score, tempo


def occurrences(score, dt, seuil, ecart_s=4.0):
    """Instants (s) des maxima de score >= seuil, espaces d'au moins ecart_s."""
    sorties, s = [], score.copy()
    while s.max() >= seuil - 1e-9:
        plateau = np.flatnonzero(s == s.max())
        j = int(plateau[0])
        sorties.append((round(j * dt, 1), float(s[j])))
        s[max(0, j - int(ecart_s / dt)):j + int(ecart_s / dt)] = 0
    return sorted(sorties)
