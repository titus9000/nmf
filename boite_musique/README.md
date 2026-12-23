# Boîte à musique

Apprendre les notes d'une boîte à musique à partir d'un seul enregistrement, par IS-NMF basse résolution.

- `pas_a_pas.ipynb` : toute l'analyse expliquée, avec les vérifications. **Commencer ici.**
- `conditionnement.ipynb` : somme des bins, bruit `eps[f]`, critère KS avec la loi gamma, parcimonie et volume.
- `conditionnement.py`, `experiences.py` : le code de ce second notebook.
- `attaques.ipynb`, `attaques.py` : pré-traitement, l'attaque et la résonance séparées par addition.
- `source_filtre.ipynb`, `source_filtre.py` : le modèle source-filtre, une excitation commune qui passe par le filtre de chaque lamelle.
- `identifiabilite.ipynb`, `identifiabilite.py` : les conditions de Gillis pour que W soit unique, la partition comme point de départ, et le workflow source-filtre reformulé.
- `notes_isolees.ipynb`, `notes_isolees.py` : le modèle source-filtre note par note sur l'enregistrement Zoom, et la NMF depuis la mélodie du cylindre.
- `cylindre.py`, `picots.csv` : la mélodie lue sur le cylindre (vidéo), et son calage sur un enregistrement.
- `onsets.ipynb`, `onsets.py` : les attaques de la NMF ramenées au tour de cylindre, et la piste à réécouter.
- `prise_lente.ipynb`, `prise_lente.py` : la prise à manivelle très lente, presque monophonique : notes alignées sur les picots, excitation comparée d'une prise à l'autre.
- `modes.ipynb`, `modes.py` : partiels des lamelles, harmoniques ou inharmoniques, comparés à une poutre encastrée-libre.
- `boite.py` : spectrogramme, réduction à 32 demi-tons, IS-NMF, statistique KS.
- `melodie.py` : comparaison des activations à la partition.
- `sons.py`, `page.py`, `page_modele.html` : sons appris et page de démo (`../docs/index.html`).
- `analyse.py` : la décomposition et le balayage de K en ligne de commande.

Les enregistrements `petit_navire.wav` et `ZOOM0008.WAV` ne sont pas dans le dépôt. Il faut les placer dans ce dossier.

    pip install -r requirements.txt
    jupyter notebook pas_a_pas.ipynb
