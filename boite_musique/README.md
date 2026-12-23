# Boîte à musique

Apprendre les notes d'une boîte à musique à partir d'un seul enregistrement, par IS-NMF basse résolution.

- `pas_a_pas.ipynb` : toute l'analyse expliquée, avec les vérifications. **Commencer ici.**
- `conditionnement.ipynb` : somme des bins, bruit `eps[f]`, critère KS avec la loi gamma, parcimonie et volume.
- `conditionnement.py`, `experiences.py` : le code de ce second notebook.
- `attaques.ipynb`, `attaques.py` : pré-traitement, l'attaque et la résonance séparées par addition.
- `source_filtre.ipynb`, `source_filtre.py` : le modèle source-filtre, une excitation commune qui passe par le filtre de chaque lamelle.
- `identifiabilite.ipynb`, `identifiabilite.py` : les conditions de Gillis pour que W soit unique, la partition comme point de départ, et le workflow source-filtre reformulé.
- `boite.py` : spectrogramme, réduction à 32 demi-tons, IS-NMF, statistique KS.
- `melodie.py` : comparaison des activations à la partition.
- `sons.py`, `page.py`, `page_modele.html` : sons appris et page de démo (`../docs/index.html`).
- `analyse.py` : la décomposition et le balayage de K en ligne de commande.

L'enregistrement `petit_navire.wav` n'est pas dans le dépôt. Il faut le placer dans ce dossier.

    pip install -r requirements.txt
    jupyter notebook pas_a_pas.ipynb
