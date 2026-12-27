from pathlib import Path
import pandas as pd

DATA = Path(__file__).resolve().parent.parent / "data"
FICHIERS_LIENS = [
    "personne-media",
    "personne-organisation",
    "organisation-organisation",
    "organisation-media",
]


def lire(nom):
    """Lit un fichier .tsv et enlève les espaces inutiles."""
    df = pd.read_csv(DATA / f"{nom}.tsv", sep="\t", dtype=str,
                     keep_default_na=False, encoding="utf-8")
    df.columns = df.columns.str.strip()
    return df.apply(lambda col: col.str.strip())


def charger_noms():
    """Renvoie un dictionnaire : nom -> media, organisation ou personne."""
    noms = {}
    for fichier, colonne, type_ in [("medias", "Nom", "media"),
                                    ("organisations", "nom", "organisation"),
                                    ("personnes", "Nom", "personne")]:
        for nom in lire(fichier)[colonne]:
            noms[nom] = type_
    return noms


def charger_liens():
    """Rassemble les 4 fichiers de liens et supprime les doublons."""
    tables = []
    for fichier in FICHIERS_LIENS:
        df = lire(fichier)
        df["fichier"] = fichier + ".tsv"  # preuve : d'où vient le lien
        tables.append(df)
    liens = pd.concat(tables, ignore_index=True).fillna("")
    liens["pourcentage"] = pd.to_numeric(liens["valeur"].str.rstrip("%"))
    liens = liens.drop_duplicates(["origine", "cible", "qualificatif", "valeur"])
    return liens[["fichier", "id", "origine", "qualificatif",
                  "pourcentage", "cible"]].reset_index(drop=True)
