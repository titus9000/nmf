"""Assemble docs/index.html : la page est autonome, les sons sont inclus dedans.

usage : python page.py ../docs
"""
import base64
import json
import sys
from pathlib import Path

docs = Path(sys.argv[1])
notes = json.loads((docs / "notes.json").read_text())
sons = {f"{n['midi']}_{v}": base64.b64encode((docs / "sons" / f"n{n['midi']}_{v}.mp3").read_bytes()).decode()
        for n in notes for v in ("modele", "extrait")}
html = (Path(__file__).parent / "page_modele.html").read_text(encoding="utf-8")
html = html.replace("/*NOTES*/[]", json.dumps([{k: n[k] for k in ("midi", "nom", "f0")} for n in notes], ensure_ascii=False))
html = html.replace("/*SONS*/{}", json.dumps(sons))
(docs / "index.html").write_text(html, encoding="utf-8")
