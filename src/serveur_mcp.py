#on enregistre le serveur
from mcp.server.fastmcp import FastMCP
import rag
from donnees import FICHIERS_LIENS, lire
from graphe import (a_un_lien_nul, actionnaires_communs as communs,
                    afficher_chaine, chaines_de_detention as chaines, construire_graphe,
                    decrire_chemin, nx, trouver_nom)

VERSION = "Le Monde diplomatique, Medias_francais, décembre 2024"
G = construire_graphe()
mcp = FastMCP("medias-francais", host="127.0.0.1", port=8765,
              stateless_http=True, log_level="CRITICAL")


def message_absent(texte, suggestions):
    if suggestions:
        return f"'{texte}' introuvable. Vouliez-vous dire : {', '.join(suggestions)} ?"
    return (f"'{texte}' est absent du corpus. On ne peut rien conclure "
            "sur ses actionnaires.")


def ecrire(chaine):
    alerte = " [ATTENTION : lien à 0 %, à vérifier]" if a_un_lien_nul(chaine) else ""
    return "- " + afficher_chaine(chaine) + alerte


@mcp.tool()
def chercher_media(nom: str) -> str:
    """Vérifie si un média, une organisation ou une personne existe dans le corpus."""
    print(f"[outil] chercher_media({nom!r})", flush=True)
    exact, suggestions = trouver_nom(G, nom)
    if exact is None:
        return message_absent(nom, suggestions)
    return f"'{exact}' est présent dans le corpus ({G.nodes[exact].get('type', 'type inconnu')})."


@mcp.tool()
def chaines_de_detention(media: str) -> str:
    """Dit à qui appartient UN média : toutes ses chaînes de propriétaires."""
    print(f"[outil] chaines_de_detention({media!r})", flush=True)
    exact, suggestions = trouver_nom(G, media)
    if exact is None:
        return message_absent(media, suggestions)
    resultat = chaines(G, exact)
    if not resultat:
        return f"Le corpus n'indique aucun actionnaire pour {exact}."
    return "\n".join([f"Chaînes de détention de {exact} :"]
                     + [ecrire(c) for c in resultat] + [f"Source : {VERSION}"])


@mcp.tool()
def actionnaires_communs(media1: str, media2: str) -> str:
    """Compare DEUX médias : cherche s'ils ont un actionnaire commun."""
    print(f"[outil] actionnaires_communs({media1!r}, {media2!r})", flush=True)
    noms = []
    for texte in (media1, media2):
        exact, suggestions = trouver_nom(G, texte)
        if exact is None:
            return message_absent(texte, suggestions)
        noms.append(exact)
    if noms[0] == noms[1]:
        return "Il faut donner deux médias différents."
    for nom in noms:
        if G.in_degree(nom) == 0:
            return (f"Le corpus n'indique aucun actionnaire pour {nom} : "
                    "la comparaison est impossible.")
    resultat = communs(G, *noms)
    lignes = []
    for cle, titre in [("documentes", "ACTIONNAIRE COMMUN DOCUMENTÉ"),
                       ("a_verifier", "LIEN DOUTEUX, À VÉRIFIER")]:
        tous = {r["actionnaire"] for r in resultat[cle]}
        for r in resultat[cle]:
            nom = r["actionnaire"]
            if nx.descendants(G, nom) & tous:
                continue  # un actionnaire commun plus proche existe déjà
            lignes.append(f"{titre} : {nom}")
            lignes += [ecrire(c) for c in r["chaines"]]
            au_dessus = sorted(nx.ancestors(G, nom) & tous)
            for a in au_dessus:
                if not nx.ancestors(G, a) & tous:  # seulement le plus haut de la chaîne
                    lignes.append(f"  Actionnaire indirect, par {nom} : {a}")
                    lignes.append(ecrire(decrire_chemin(G, nx.shortest_path(G, a, nom))))
    if not lignes:
        lignes.append(f"Aucun actionnaire commun entre {noms[0]} et {noms[1]} dans le "
                      "corpus. Cela ne prouve pas qu'il n'en existe aucun.")
    return "\n".join(lignes + [f"Source : {VERSION}"])


@mcp.tool()
def verifier_lien(preuve: str) -> str:
    """Relit la ligne d'origine d'une preuve, par exemple 'organisation-media.tsv#131'."""
    print(f"[outil] verifier_lien({preuve!r})", flush=True)
    fichier, _, id_ = preuve.strip().partition("#")
    fichier = fichier.removesuffix(".tsv")
    if fichier not in FICHIERS_LIENS:
        return "Preuve invalide. Format attendu : organisation-media.tsv#131"
    table = lire(fichier)
    lignes = table[table["id"] == id_.strip()].drop_duplicates().to_dict("records")
    if not lignes:
        return f"Aucune ligne avec l'id {id_} dans {fichier}.tsv."
    texte = "\n".join(f"{fichier}.tsv : {ligne}" for ligne in lignes)
    if any(ligne["valeur"] in ("0%", "0.00%") for ligne in lignes):
        texte += ("\nATTENTION : participation de 0 %. Ce lien ne permet pas "
                  "d'affirmer qu'il y a un actionnaire commun.")
    return texte


@mcp.tool()
def calculer_part(proprietaire: str, media: str) -> str:
    """Calcule la part indirecte d'un propriétaire dans un média, en multipliant les pourcentages."""
    print(f"[outil] calculer_part({proprietaire!r}, {media!r})", flush=True)
    noms = []
    for texte in (proprietaire, media):
        exact, suggestions = trouver_nom(G, texte)
        if exact is None:
            return message_absent(texte, suggestions)
        noms.append(exact)
    chemins = [decrire_chemin(G, c) for c in nx.all_simple_paths(G, *noms)]
    if not chemins:
        return f"Aucune chaîne ne relie {noms[0]} à {noms[1]} dans le corpus."
    lignes = []
    for chaine in chemins:
        lignes.append(ecrire(chaine))
        if any(lien["qualificatif"] != "égal à" or lien["pourcentage"] is None
               for lien in chaine):
            lignes.append("  Calcul impossible : un lien n'a pas de pourcentage exact.")
            continue
        part = 100
        for lien in chaine:
            part *= lien["pourcentage"] / 100
        detail = " x ".join(f"{lien['pourcentage']:g} %" for lien in chaine)
        lignes.append(f"  Calcul : {detail} = {part:.2f} %")
    return "\n".join(lignes)

@mcp.tool()
def chercher_documentation(question: str) -> str:
    """Cherche dans la documentation : méthode, limites, date des données, fiche d'un média."""
    print(f"[outil] chercher_documentation({question!r})", flush=True)
    return "\n".join(f"[{p['preuve']}] {p['texte']}" for p in rag.rechercher(question))

if __name__ == "__main__":
    print("Serveur MCP prêt : http://127.0.0.1:8765/mcp (Ctrl+C pour arrêter)", flush=True)
    mcp.run(transport="streamable-http")
