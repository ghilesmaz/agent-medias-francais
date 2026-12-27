#on enregistre l'agent
import re
from typing import Annotated, TypedDict

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_mcp_adapters.client import MultiServerMCPClient
from langchain_ollama import ChatOllama
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages

MODELE = "qwen3:1.7b"
URL_MCP = "http://127.0.0.1:8765/mcp"
MAX_TOURS = 6  # condition d'arrêt : nombre maximum d'appels au modèle par question

CONSIGNE = """Tu enquêtes sur les propriétaires des médias français.

Choisis l'outil adapté :
- à qui appartient UN média : chaines_de_detention
- DEUX médias ont-ils un actionnaire commun : actionnaires_communs
- quelle part possède un propriétaire : calculer_part
- relire une preuve ou un lien à 0 % : verifier_lien
- date, méthode, limites des données, fiche d'un média : chercher_documentation

Règles :
- Utilise toujours un outil avant de répondre. N'utilise jamais tes propres connaissances.
- Si la question est incomplète (« Et avec X ? »), reprends les médias de la question précédente.
- Réponds en français, en 1 à 3 phrases, seulement à la question posée.
- N'ajoute aucune information qui n'est pas dans les résultats des outils."""


class Etat(TypedDict):
    messages: Annotated[list, add_messages]  # la mémoire de la conversation
    tours: int      # appels au modèle pour la question en cours
    rappels: list   # rappels déjà envoyés pour la question en cours


def est_question(message):
    return isinstance(message, HumanMessage) and message.name != "rappel"


def couper(messages):
    """Sépare les anciens échanges de la question en cours."""
    debut = max(i for i, m in enumerate(messages) if est_question(m))
    return messages[:debut], messages[debut:]


def nettoyer(messages, taille=None):
    """Enlève les réponses données trop vite et raccourcit les vieux résultats."""
    propres = []
    for m in messages:
        if isinstance(m, AIMessage) and not m.tool_calls and m.name != "finale":
            continue
        if isinstance(m, ToolMessage) and taille and len(m.content) > taille:
            m = m.model_copy(update={"content": m.content[:taille] + "..."})
        propres.append(m)
    return propres


def resumer_memoire(anciens, nb_questions=2):
    """Garde les 2 dernières questions, avec les outils utilisés et les réponses."""
    debuts = [i for i, m in enumerate(anciens) if est_question(m)][-nb_questions:]
    recents = anciens[debuts[0]:] if debuts else []
    return nettoyer([m for m in recents if m.name != "rappel"], taille=300)


def outils_deja_utilises(messages):
    return {m.name for m in messages if isinstance(m, ToolMessage)}


def extraire_preuves(messages):
    """Liste les références présentes dans les résultats de la question en cours."""
    _, en_cours = couper(messages)
    texte = "\n".join(m.content for m in en_cours if isinstance(m, ToolMessage))
    trouvees = re.findall(r"[a-z-]+\.tsv#\d+|README\.md, passage \d+|medias\.tsv, [^\]]+", texte)
    return list(dict.fromkeys(trouvees))  # sans doublons, dans l'ordre


def choisir_rappel(etat):
    """Repère une réponse donnée trop vite. Renvoie (nom, texte) ou None."""
    _, en_cours = couper(etat["messages"])
    outils_utilises = outils_deja_utilises(en_cours)
    resultats = "\n".join(m.content for m in en_cours if isinstance(m, ToolMessage))
    liens_nuls = re.findall(r"égal à 0 % \| ([^\]]+)\]", resultats)
    if not outils_utilises:
        rappel = "outil", ("Appelle maintenant un outil pour répondre à cette question : "
                           f"« {en_cours[0].content} »")
    elif liens_nuls and "verifier_lien" not in outils_utilises:
        rappel = "verification", (f"Un lien est à 0 %. Vérifie la preuve {liens_nuls[0]} "
                                  "avec l'outil verifier_lien avant de conclure.")
    else:
        return None
    return None if rappel[0] in etat["rappels"] else rappel


async def creer_agent(modele=MODELE):
    client = MultiServerMCPClient({"medias": {"url": URL_MCP, "transport": "streamable_http"}})
    outils = {o.name: o for o in await client.get_tools()}
    llm = ChatOllama(model=modele, temperature=0, reasoning=False,
                     num_ctx=8192, num_predict=500)
    llm_outils = llm.bind_tools(list(outils.values()))
    # plus lent mais plus fiable : utilisé seulement si le modèle a oublié les outils
    llm_reflexion = ChatOllama(model=modele, temperature=0, reasoning=True, num_ctx=8192,
                               num_predict=1500).bind_tools(list(outils.values()))

    async def reflechir(etat):
        """Le modèle choisit un outil ou rédige la réponse."""
        anciens, en_cours = couper(etat["messages"])
        messages = ([SystemMessage(CONSIGNE)] + resumer_memoire(anciens)
                    + nettoyer(en_cours))
        modele_choisi = llm_outils
        if etat["tours"] + 1 >= MAX_TOURS:
            modele_choisi = llm
            messages.append(HumanMessage("Conclus maintenant avec les résultats obtenus.",
                                         name="rappel"))
        elif "outil" in etat["rappels"] and not outils_deja_utilises(en_cours):
            modele_choisi = llm_reflexion
        reponse = await modele_choisi.ainvoke(messages)
        return {"messages": [reponse], "tours": etat["tours"] + 1}

    async def agir(etat):
        """Exécute les outils demandés, par le serveur MCP."""
        _, en_cours = couper(etat["messages"])
        deja_faits = [(a["name"], a["args"]) for m in en_cours[:-1]
                      if isinstance(m, AIMessage) for a in m.tool_calls]
        resultats = []
        for appel in en_cours[-1].tool_calls:
            if appel["name"] not in outils:
                texte = f"Outil inconnu. Outils possibles : {', '.join(outils)}"
            elif (appel["name"], appel["args"]) in deja_faits:
                texte = "Appel déjà fait. Utilise le résultat précédent pour répondre."
            else:
                try:
                    sortie = await outils[appel["name"]].ainvoke(appel["args"])
                    texte = (sortie if isinstance(sortie, str)
                             else "\n".join(bloc["text"] for bloc in sortie))
                except Exception as erreur:
                    texte = f"Erreur : {erreur}"
            resultats.append(ToolMessage(texte, tool_call_id=appel["id"], name=appel["name"]))
        return {"messages": resultats}

    def rappeler(etat):
        """Demande au modèle de faire une vérification oubliée."""
        nom, texte = choisir_rappel(etat)
        return {"messages": [HumanMessage(texte, name="rappel")],
                "rappels": etat["rappels"] + [nom]}

    def finir(etat):
        """Marque la dernière réponse comme réponse finale."""
        derniere = etat["messages"][-1]
        texte = derniere.content or "Je n'ai pas pu conclure."
        if not outils_deja_utilises(couper(etat["messages"])[1]):
            texte = "Je n'ai pas pu vérifier dans le corpus, donc je ne réponds pas."
        return {"messages": [AIMessage(texte, id=derniere.id, name="finale")]}

    def aiguiller(etat):
        """Décide de la suite après chaque réflexion."""
        if etat["tours"] >= MAX_TOURS:
            return "finir"
        if etat["messages"][-1].tool_calls:
            return "agir"
        return "rappeler" if choisir_rappel(etat) else "finir"

    graphe = StateGraph(Etat)
    for noeud in (reflechir, agir, rappeler, finir):
        graphe.add_node(noeud.__name__, noeud)
    graphe.add_edge(START, "reflechir")
    graphe.add_conditional_edges("reflechir", aiguiller, ["agir", "rappeler", "finir"])
    graphe.add_edge("agir", "reflechir")
    graphe.add_edge("rappeler", "reflechir")
    graphe.add_edge("finir", END)
    return graphe.compile(checkpointer=InMemorySaver())


async def demander(agent, question, fil="demo"):
    """Pose une question et affiche chaque étape. Même fil = même mémoire."""
    print(f"QUESTION : {question}")
    config = {"configurable": {"thread_id": fil}}
    entree = {"messages": [HumanMessage(question)], "tours": 0, "rappels": []}
    async for etape in agent.astream(entree, config, stream_mode="updates"):
        for noeud, maj in etape.items():
            for m in maj["messages"]:
                if noeud == "reflechir":
                    for appel in m.tool_calls:
                        print(f"\n[CHOIX] {appel['name']}({appel['args']})")
                elif noeud == "agir":
                    print(f"[RÉSULTAT] {m.content}")
                elif noeud == "rappeler":
                    print(f"\n[RAPPEL] {m.content}")
                elif noeud == "finir":
                    print(f"\nRÉPONSE : {m.content}")
    etat = (await agent.aget_state(config)).values
    print(f"PREUVES : {'; '.join(extraire_preuves(etat['messages'])) or 'aucune'}")
    print(f"(appels au modèle : {etat['tours']})")
    return etat
