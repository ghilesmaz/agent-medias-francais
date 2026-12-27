#on enregistre l'agent avec validation humaine
import json
import uuid

from agent import (AIMessage, ChatOllama, CONSIGNE, END, Etat, HumanMessage, InMemorySaver,
                   MAX_TOURS, MODELE, MultiServerMCPClient, START, StateGraph, SystemMessage,
                   ToolMessage, URL_MCP, choisir_rappel, couper, extraire_preuves, nettoyer,
                   outils_deja_utilises, re, resumer_memoire)
from langgraph.types import Command, interrupt


class EtatFinal(Etat):
    limite: int      # nombre d'appels au modèle à ne pas dépasser
    validee: bool    # True si l'utilisateur a validé la réponse


def schema_choix(outils):
    """Schéma JSON qui oblige le modèle à choisir un outil existant."""
    return {"anyOf": [
        {"type": "object",
         "properties": {"name": {"type": "string", "enum": [nom]},
                        "arguments": {"type": "object",
                                      "properties": {a: {"type": "string"} for a in outil.args},
                                      "required": list(outil.args)}},
         "required": ["name", "arguments"]}
        for nom, outil in outils.items()]}


def lire_choix(texte):
    """Transforme le JSON du modèle en appel d'outil. None si le JSON est invalide."""
    try:
        # on garde ce qui est entre accolades, même si du texte entoure le JSON
        choix = json.loads(texte[texte.index("{"):texte.rindex("}") + 1])
        return AIMessage("", tool_calls=[{"name": choix["name"], "args": dict(choix["arguments"]),
                                          "id": str(uuid.uuid4())}])
    except (ValueError, KeyError, TypeError):
        return None


def nombres(texte):
    """Les pourcentages d'un texte, écrits de la même façon (18.80 -> 18.8)."""
    return {float(n.replace(",", ".")) for n in re.findall(r"(\d+(?:[.,]\d+)?)\s*%", texte)}

def choisir_rappel_final(etat):
    """Ajoute un cas aux rappels de agent.py : un nom mal écrit."""
    dernier = [m for m in couper(etat["messages"])[1] if isinstance(m, ToolMessage)][-1:]
    trouve = dernier and re.search(r"introuvable\. Vouliez-vous dire : (.+) \?",
                                   dernier[0].content)
    if trouve and "nom" not in etat["rappels"]:
        return "nom", (f"Nom mal écrit. Rappelle l'outil {dernier[0].name} avec le nom "
                       f"exact : {trouve.group(1)}.")
    return choisir_rappel(etat)


def preparer_controle(etat):
    """Rassemble ce que l'utilisateur doit voir avant de valider."""
    _, en_cours = couper(etat["messages"])
    extraits = [m.content for m in en_cours if isinstance(m, ToolMessage)
                and not m.content.startswith("Appel déjà fait")]
    reponse = etat["messages"][-1].content
    preuves = extraire_preuves(etat["messages"])
    inconnus = nombres(reponse) - nombres("\n".join(extraits))
    alertes = [f"{n:g} % n'apparaît dans aucun résultat d'outil" for n in sorted(inconnus)]
    if not extraits:
        alertes.append("aucun outil n'a été utilisé")
    elif not preuves:
        alertes.append("aucune preuve. Validez seulement si la réponse dit que "
                       "l'information manque")
    return {"reponse": reponse, "extraits": extraits, "alertes": alertes, "preuves": preuves}

async def creer_agent_final(modele=MODELE):
    client = MultiServerMCPClient({"medias": {"url": URL_MCP, "transport": "streamable_http"}})
    outils = {o.name: o for o in await client.get_tools()}
    reglages = {"model": modele, "temperature": 0, "num_ctx": 8192}
    llm = ChatOllama(**reglages, reasoning=False, num_predict=500)
    llm_outils = llm.bind_tools(list(outils.values()))
    llm_reflexion = ChatOllama(**reglages, reasoning=True,
                               num_predict=1500).bind_tools(list(outils.values()))
    # premier tour : le modèle choisit l'outil, mais il est obligé d'en choisir un
    llm_choix = ChatOllama(**reglages, reasoning=False, num_predict=200,
                           format=schema_choix(outils))
    liste = "\n".join(f"- {nom}({', '.join(o.args)}) : {o.description}"
                      for nom, o in outils.items())
    consigne_choix = (f"{CONSIGNE}\n\nOutils :\n{liste}\n\nChoisis UN outil. Réponds seulement "
                      'en JSON : {"name": "...", "arguments": {...}}')

    async def reflechir(etat):
        """Le modèle choisit un outil ou rédige la réponse."""
        anciens, en_cours = couper(etat["messages"])
        historique = resumer_memoire(anciens) + nettoyer(en_cours)
        if etat["tours"] == 0:
            choix = await llm_choix.ainvoke([SystemMessage(consigne_choix)] + historique)
            return {"messages": [lire_choix(choix.content) or choix], "tours": 1}
        modele_choisi = llm_outils
        if etat["tours"] + 1 >= etat["limite"]:
            modele_choisi = llm
            historique.append(HumanMessage("Conclus maintenant avec les résultats obtenus.",
                                           name="rappel"))
        elif "outil" in etat["rappels"] and not outils_deja_utilises(en_cours):
            modele_choisi = llm_reflexion
        reponse = await modele_choisi.ainvoke([SystemMessage(CONSIGNE)] + historique)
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
        nom, texte = choisir_rappel_final(etat)
        return {"messages": [HumanMessage(texte, name="rappel")],
                "rappels": etat["rappels"] + [nom]}

    def proposer(etat):
        """Prépare la réponse qui sera soumise à l'utilisateur."""
        derniere = etat["messages"][-1]
        texte = derniere.content or "Je n'ai pas pu conclure."
        if not outils_deja_utilises(couper(etat["messages"])[1]):
            texte = "Je n'ai pas pu vérifier dans le corpus, donc je ne réponds pas."
        return {"messages": [AIMessage(texte, id=derniere.id, name="finale")]}

    def valider(etat):
        """Met l'agent en pause et attend la décision de l'utilisateur."""
        correction = interrupt(preparer_controle(etat))
        if not correction:
            return {"validee": True}
        refusee = etat["messages"][-1]
        demande = (f"Ta réponse était : « {refusee.content} » L'utilisateur demande cette "
                   f"correction : « {correction} » Donne une nouvelle réponse corrigée.")
        return {"messages": [AIMessage(refusee.content, id=refusee.id, name="refusee"),
                             HumanMessage(demande, name="rappel")],
                "limite": etat["tours"] + MAX_TOURS}

    def aiguiller(etat):
        """Décide de la suite après chaque réflexion."""
        if etat["tours"] >= etat["limite"]:
            return "proposer"
        if etat["messages"][-1].tool_calls:
            return "agir"
        return "rappeler" if choisir_rappel_final(etat) else "proposer"

    graphe = StateGraph(EtatFinal)
    for noeud in (reflechir, agir, rappeler, proposer, valider):
        graphe.add_node(noeud.__name__, noeud)
    graphe.add_edge(START, "reflechir")
    graphe.add_conditional_edges("reflechir", aiguiller, ["agir", "rappeler", "proposer"])
    graphe.add_edge("agir", "reflechir")
    graphe.add_edge("rappeler", "reflechir")
    graphe.add_edge("proposer", "valider")
    graphe.add_conditional_edges("valider", lambda e: END if e["validee"] else "reflechir",
                                 ["reflechir", END])
    return graphe.compile(checkpointer=InMemorySaver())


def demander_avis(controle):
    """Affiche les preuves, puis demande : valider ou corriger ?"""
    print("\n========== À VÉRIFIER AVANT DE VALIDER ==========")
    print(f"RÉPONSE PROPOSÉE : {controle['reponse']}\n\nEXTRAITS ET CALCULS :")
    for extrait in controle["extraits"]:
        print(extrait[:1200] + "\n")
    print("PREUVES :", "; ".join(controle["preuves"]) or "aucune")
    for alerte in controle["alertes"]:
        print("ALERTE :", alerte)
    while True:
        choix = input("v = valider, c = corriger : ").strip().lower()
        if choix == "v":
            return ""
        if choix == "c":
            correction = input("Que faut-il corriger ? ").strip()
            if correction:
                return correction


async def enqueter(agent, question, fil="demo", avis=demander_avis):
    """Mène l'enquête, s'arrête pour la validation, puis reprend."""
    print(f"QUESTION : {question}")
    config = {"configurable": {"thread_id": fil}}
    entree = {"messages": [HumanMessage(question)], "tours": 0, "rappels": [],
              "limite": MAX_TOURS, "validee": False}
    while entree is not None:
        suite = None
        async for etape in agent.astream(entree, config, stream_mode="updates"):
            for noeud, maj in etape.items():
                if noeud == "__interrupt__":
                    decision = avis(maj[0].value)
                    if decision:
                        print(f"\n[CORRECTION DEMANDÉE] {decision}")
                    suite = Command(resume=decision)
                    continue
                for m in maj.get("messages", []):
                    if noeud == "reflechir":
                        for appel in m.tool_calls:
                            print(f"\n[CHOIX] {appel['name']}({appel['args']})")
                    elif noeud == "agir":
                        print(f"[RÉSULTAT] {m.content.splitlines()[0]}")
                    elif noeud == "rappeler":
                        print(f"\n[RAPPEL] {m.content}")
        entree = suite
    etat = (await agent.aget_state(config)).values
    print(f"\nRÉPONSE VALIDÉE : {etat['messages'][-1].content}")
    print(f"(appels au modèle : {etat['tours']})")
    return etat
