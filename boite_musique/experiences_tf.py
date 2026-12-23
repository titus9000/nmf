"""Experiences de temps_frequence.ipynb : une fonction par tache, lancees en parallele."""
import temps_frequence as T  # d'abord : regle le nombre de fils de calcul de numpy
import numpy as np

K = 18
DUREE_SIM = 35 * T.FS
REGLAGE = dict(l_min=256, avant=1.0, apres=4.0)   # fenetre variable ; regle sur les simulations 0 et 1

# nom -> (trames, depart, seconde passe). Trames : longueur fixe, ou l_min de la fenetre variable.
METHODES = {
    "32 demi-tons, puis W fin": (4096, "bas", None),
    "pleine résolution, départ au hasard": (4096, "hasard", None),
    "pleine résolution, départ sur les pics": (4096, "pics", None),
    "fixe 128 ms": (2048, "pics", None),
    "fixe 64 ms": (1024, "pics", None),
    "fixe 256 ms, puis H à 32 ms": (4096, "pics", 512),
    "variable, 16 à 512 ms": ("exact", "pics", None),
    "variable, dates fausses de ±10 ms": ("bouge", "pics", None),
    "variable, 1 date sur 5 oubliée": ("oubli", "pics", None),
    "fixe 64 ms, puis H à 16 ms": (1024, "pics", 256),
}


def analyser(x, methode, dates, seed=0, niter=150):
    trames, depart, passe2 = METHODES[methode]
    if isinstance(trames, str):
        r = np.random.default_rng(seed)
        if trames == "bouge":
            dates = dates + r.normal(0, 0.010 * T.FS, len(dates))
        if trames == "oubli":
            dates = dates[r.random(len(dates)) > 0.2]
        trames = T.pavage(len(x), dates, **REGLAGE)
    a = T.Analyse(x, trames)
    if depart == "bas":
        T.basse_resolution(a, K, niter)
    elif depart == "hasard":                                 # meilleur cout de trois departs
        a.W, a.H, a.J = min((T.is_nmf(a.V, a.B, K, a.eps, seed=s, niter=niter) for s in range(3)), key=lambda z: z[2][-1])
    else:
        a.nmf(K, niter=niter)
    return a.raffiner(passe2) if passe2 else a


def simulation(tache):
    """SDR de chaque lamelle, erreurs de date (ms) sur les pincements bien separes, cout."""
    methode, dates, seed = tache
    S, joue = T.simuler(dates, DUREE_SIM, seed)
    x = S.sum(axis=0)
    a = analyser(x, methode, T.attaques(x), seed)            # dates detectees, pas les vraies
    Y = a.sources()
    M = np.array([T.sdr(s, Y) for s in S[:-2]])
    t, H = a.activations()
    err = []
    for t0, k in joue:
        repincee = any(j == k and 0 < abs(u - t0) < 0.15 * T.FS for u, j in joue)
        if M[k].max() > 8 and not repincee:
            err.append(1000 * (T.montee(t, H[M[k].argmax()], t0 / T.FS) - t0 / T.FS))
    return T.apparier(S[:-2], Y), np.array(err), a.J[-1]


def plafond(tache):
    """Masques ideaux (sources connues) : ce que la transformee permet au mieux."""
    trames, dates, seed = tache
    S, _ = T.simuler(dates, DUREE_SIM, seed)
    p = T.pavage_fixe(DUREE_SIM, trames) if isinstance(trames, int) else T.pavage(DUREE_SIM, dates, **REGLAGE)
    Y = T.masques_ideaux(S, T.Transformee(DUREE_SIM, *p))
    return T.sdr(S, Y)


def reel(tache):
    """Enregistrement, en entier ou par moities : W, activations, cout, KS."""
    x, methode, seed = tache
    a = analyser(x, methode, T.attaques(x), seed)
    return a.W, a.activations(), a.J[-1], a.ks()


def balayage(tache):
    x, K_ = tache
    a = T.Analyse(x, 4096).nmf(K_, niter=150)
    return a.J[-1], a.ks()
