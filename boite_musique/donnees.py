"""Trouve les enregistrements, et les telecharge s'ils manquent.

Ils sont trop lourds pour le depot : ils sont sur le site d'Augustin (ADRESSE).
`enregistrement("ZOOM0008.WAV")` rend le chemin d'un fichier local, cherche dans l'ordre :
1. le chemin donne, s'il existe (donc aussi une copie posee a cote du notebook) ;
2. le dossier de la variable d'environnement DOSSIER_BOITE, si elle est definie ;
3. sinon le site : le fichier est telecharge une seule fois, a cote de ce module.

usage : python donnees.py                 les trois enregistrements (240 Mo)
        python donnees.py ZOOM0008.WAV    un seul fichier
"""
import hashlib, os, sys, urllib.request
from pathlib import Path

ADRESSE = "https://www.edumath.net/research/boite_musique/"
ICI = Path(__file__).resolve().parent
# nom : (taille en octets, empreinte SHA-256 de l'original)
FICHIERS = {
    "petit_navire.wav": (6233132, "67d0c1bb093e7cf979d0fd22c760cb1864d45cf8f8f57db9f0dadd6995f14b01"),
    "ZOOM0008.WAV": (61771136, "2dc22d439a1dee709dd2f5f0b0950f6265ea1eac4622dcacfcdde28e4d88159c"),
    "ZOOM0009.WAV": (183046016, "57247ee9cdf02c271aed3f432d82a39848ef8b5f20f2aef4de135c852ee824aa"),
    "VID_20261223_140916.mp4": (94716792, "fe11bd302a9bb2b185c492c3408abda6b9b30b88298c143a39b7546e67d05bcf"),
}


def enregistrement(chemin):
    """Chemin local de l'enregistrement, telecharge au besoin."""
    chemin = Path(chemin)
    if chemin.exists():
        return str(chemin)
    nom = chemin.name
    if nom not in FICHIERS or chemin.parent != Path("."):
        raise FileNotFoundError(f"{chemin} est introuvable. Fichiers telechargeables : {', '.join(FICHIERS)}")
    for dossier in filter(None, [os.environ.get("DOSSIER_BOITE"), ICI]):
        if (Path(dossier) / nom).exists():
            return str(Path(dossier) / nom)
    return str(telecharger(nom, ICI / nom))


def telecharger(nom, cible):
    """Telecharge dans un fichier .part, renomme seulement si l'empreinte est la bonne."""
    taille, attendue = FICHIERS[nom]
    print(f"Telechargement de {nom} ({taille/1e6:.0f} Mo) depuis {ADRESSE}")
    partiel, empreinte = cible.with_name(f"{nom}.{os.getpid()}.part"), hashlib.sha256()
    try:
        with urllib.request.urlopen(ADRESSE + nom, timeout=60) as r, open(partiel, "wb") as f:
            while bloc := r.read(1 << 20):
                f.write(bloc)
                empreinte.update(bloc)
        if empreinte.hexdigest() != attendue:
            raise OSError(f"{nom} : le fichier recu n'est pas l'original (coupure, ou fichier change sur le site)")
        partiel.replace(cible)
    finally:
        partiel.unlink(missing_ok=True)
    return cible


if __name__ == "__main__":
    for nom in sys.argv[1:] or [n for n in FICHIERS if n.lower().endswith(".wav")]:
        print(enregistrement(nom))
