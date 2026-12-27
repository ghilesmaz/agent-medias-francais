#on enregistre le RAG
import hashlib
import re

import numpy as np
from langchain_ollama import OllamaEmbeddings

from donnees import DATA, charger_liens, lire

MODELE = "qwen3-embedding:0.6b"
CACHE = DATA.parent / "index_rag.npz"
CONSIGNE = ("Instruct: Retrouve les passages qui répondent à la question "
            "sur la propriété des médias français\nQuery: ")
embeddings = OllamaEmbeddings(model=MODELE)
_index = None  # chargé une seule fois


def passages_donnees():
    """Transforme chaque fiche média et chaque lien en phrase."""
    passages = []
    for m in lire("medias").to_dict("records"):
        details = [m[c] for c in ("Type", "Periodicite", "Echelle", "Prix") if m[c]]
        if m["Disparu"]:
            details.append("média disparu")
        passages.append({"type": "donnees", "preuve": f"medias.tsv, {m['Nom']}",
                         "noms": [m["Nom"]],
                         "texte": f"Fiche du média {m['Nom']} : {', '.join(details)}."})
    for lien in charger_liens().to_dict("records"):
        pct = lien["pourcentage"]
        part = "" if pct != pct else f" {pct:g} %"
        alerte = " Lien à 0 %, à vérifier." if pct == 0 else ""
        passages.append({"type": "donnees", "preuve": f"{lien['fichier']}#{lien['id']}",
                         "noms": [lien["origine"], lien["cible"]],
                         "texte": f"{lien['origine']} est actionnaire de {lien['cible']} "
                                  f"({lien['qualificatif']}{part}).{alerte}"})
    return passages

def passages_documentation(taille=480):
    """Découpe le README et regroupe les paragraphes courts qui se suivent."""
    texte = (DATA / "README.md").read_text(encoding="utf-8")
    texte = re.sub(r"!\[.*?\]\(.*?\)", "", texte)         # enlève les images
    texte = re.sub(r"\[(.*?)\]\(.*?\)", r"\1", texte)     # garde le texte des liens
    paragraphes = [re.sub(r"[*#]", "", p).strip() for p in re.split(r"\n\s*\n", texte)]
    groupes = [""]
    for p in filter(None, paragraphes):
        if len(groupes[-1]) >= taille:
            groupes.append("")
        groupes[-1] = (groupes[-1] + "\n" + p).strip()
    return [{"type": "documentation", "texte": g, "preuve": f"README.md, passage {i}"}
            for i, g in enumerate(groupes, 1)]


def charger_index():
    """Calcule les vecteurs une seule fois, puis les relit depuis le disque."""
    global _index
    if _index is None:
        passages = passages_documentation() + passages_donnees()
        textes = [p["texte"] for p in passages]
        signature = hashlib.md5("\n".join([MODELE] + textes).encode()).hexdigest()
        if CACHE.exists() and str(np.load(CACHE)["signature"]) == signature:
            vecteurs = np.load(CACHE)["vecteurs"]
        else:
            print(f"Calcul de {len(textes)} vecteurs, patientez...", flush=True)
            vecteurs = np.array(embeddings.embed_documents(textes), dtype="float32")
            vecteurs /= np.linalg.norm(vecteurs, axis=1, keepdims=True)
            np.savez(CACHE, vecteurs=vecteurs, signature=signature)
        _index = passages, vecteurs
    return _index


def est_cite(passage, question):
    """Un passage de données est utile si la question cite son nom (avec majuscules)."""
    question = question.replace("'", "’")
    return any(re.search(rf"(?<!\w){re.escape(nom.replace(chr(39), '’'))}(?!\w)", question)
               for nom in passage["noms"])


def rechercher(question, n_doc=2, n_donnees=2):
    """Renvoie les passages les plus proches : documentation + données citées."""
    passages, vecteurs = charger_index()
    q = np.array(embeddings.embed_query(CONSIGNE + question))
    scores = vecteurs @ (q / np.linalg.norm(q))
    ordre = [int(i) for i in np.argsort(-scores)]
    doc = [i for i in ordre if passages[i]["type"] == "documentation"][:n_doc]
    donnees = [i for i in ordre if passages[i]["type"] == "donnees"
               and est_cite(passages[i], question)][:n_donnees]
    return [{**passages[i], "score": round(float(scores[i]), 3)} for i in doc + donnees]
