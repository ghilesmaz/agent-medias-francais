#on enregistre les fct
import difflib
import re
import unicodedata

import networkx as nx
from donnees import charger_liens, charger_noms


def construire_graphe():
    """Chaque flèche va du propriétaire vers ce qu'il possède."""
    G = nx.DiGraph()
    for nom, type_ in charger_noms().items():
        G.add_node(nom, type=type_)
    for lien in charger_liens().to_dict("records"):
        pct = lien["pourcentage"]
        G.add_edge(lien["origine"], lien["cible"],
                   qualificatif=lien["qualificatif"],
                   pourcentage=None if pct != pct else pct,  # NaN -> None
                   preuve=f"{lien['fichier']}#{lien['id']}")
    return G


def simplifier(texte):
    """Enlève accents, majuscules et ponctuation pour comparer les noms."""
    texte = unicodedata.normalize("NFD", texte.lower())
    texte = "".join(c for c in texte if unicodedata.category(c) != "Mn")
    return " ".join(re.findall(r"[a-z0-9+&]+", texte))


def sans_article(cle):
    """'le parisien' -> 'parisien'"""
    return re.sub(r"^(le|la|les|l) ", "", cle)


def trouver_nom(G, texte):
    """Renvoie (nom exact ou None, suggestions)."""
    index = {simplifier(nom): nom for nom in G.nodes}
    cle = simplifier(texte)
    if cle in index:
        return index[cle], []
    # même nom, à l'article près (Parisien -> Le Parisien), s'il n'y en a qu'un
    memes = [nom for c, nom in index.items() if sans_article(c) == sans_article(cle)]
    if len(memes) == 1:
        return memes[0], []
    proches = difflib.get_close_matches(cle, index, n=3, cutoff=0.75)
    return None, memes or [index[p] for p in proches]


def decrire_chemin(G, chemin):
    """Transforme une suite de noms en liste de liens avec leurs preuves."""
    return [{"proprietaire": a, "possede": b, **G.edges[a, b]}
            for a, b in zip(chemin, chemin[1:])]


def a_un_lien_nul(chaine):
    return any(lien["pourcentage"] == 0 for lien in chaine)


def chaines_de_detention(G, nom):
    """Toutes les chaînes, des propriétaires ultimes jusqu'au nom donné."""
    ultimes = [a for a in nx.ancestors(G, nom) if G.in_degree(a) == 0]
    return [decrire_chemin(G, chemin)
            for u in sorted(ultimes)
            for chemin in nx.all_simple_paths(G, u, nom)]


def actionnaires_communs(G, nom1, nom2):
    """Sépare les liens documentés des liens douteux (qui passent par 0 %)."""
    resultat = {"documentes": [], "a_verifier": []}
    communs = nx.ancestors(G, nom1) & nx.ancestors(G, nom2)
    for actionnaire in sorted(communs):
        chaines, douteux = [], False
        for nom in (nom1, nom2):
            toutes = [decrire_chemin(G, c)
                      for c in nx.all_simple_paths(G, actionnaire, nom)]
            valides = [c for c in toutes if not a_un_lien_nul(c)]
            douteux = douteux or not valides
            chaines.append(min(valides or toutes, key=len))
        cle = "a_verifier" if douteux else "documentes"
        resultat[cle].append({"actionnaire": actionnaire, "chaines": chaines})
    return resultat


def afficher_chaine(chaine):
    """Écrit une chaîne sous une forme lisible."""
    texte = chaine[0]["proprietaire"]
    for lien in chaine:
        pct = lien["pourcentage"]
        info = lien["qualificatif"] + ("" if pct is None else f" {pct:g} %")
        texte += f" --[{info} | {lien['preuve']}]--> {lien['possede']}"
    return texte
