# 🎓 Smart University Agents — Assistant Multi-Agents Universitaire (ENSTAB)

![Python](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)
![LangGraph](https://img.shields.io/badge/LangGraph-StateGraph-1C3C3C)
![ChromaDB](https://img.shields.io/badge/Vector%20Store-ChromaDB-FF6F00)
![Streamlit](https://img.shields.io/badge/UI-Streamlit-FF4B4B?logo=streamlit&logoColor=white)
![Ruff](https://img.shields.io/badge/Linter-Ruff-D7FF64)
![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)

Système multi-agents orchestré avec **LangGraph** et propulsé par **RAG (Retrieval-Augmented Generation)** sur **ChromaDB**, conçu pour orienter et assister les élèves-ingénieurs sur trois volets clés : **pédagogie**, **administration** et **orientation**.

---

## 1. Description et objectifs du projet

Dans une école d'ingénieurs (ici modélisée autour de l'**ENSTAB**), les étudiants sollicitent quotidiennement des informations dispersées entre polycopiés de cours, règlements intérieurs, calendriers académiques, guides de PFE et catalogues de filières.

**Objectifs principaux :**
- **Routage intelligent d'intention** via un agent coordinateur produisant une sortie structurée (`pedagogique`, `administratif`, `orientation`, `mixte`, `ambigu`, `hors_perimetre`).
- **Spécialisation et isolation des connaissances** : chaque agent RAG interroge **sa propre collection ChromaDB** avec filtrage par métadonnées.
- **Zéro hallucination** : réponses strictement ancrées dans les extraits récupérés, citations systématiques `[fichier, p. X]`, et réponse explicite *« Je ne sais pas »* si le contexte est insuffisant.
- **Gestion des cas complexes** : requêtes mixtes (combinaison séquentielle de 2 agents spécialisés), questions ambiguës (demande de précision contextualisée par l'historique) et questions hors périmètre (refus poli).
- **Extensibilité sans code** : dépôt direct de vos vrais PDF/Markdown dans `data/` puis ré-indexation via `python -m src.ingest --reset`.

---

## 2. Architecture du système

### Diagramme du graphe LangGraph

Le diagramme ci-dessous est généré directement depuis le graphe compilé (`src/graph.py` → `docs/graph.mmd`) :

```mermaid
graph TD;
	__start__([__start__]):::first
	coordinateur(coordinateur)
	agent_pedagogique(agent_pedagogique)
	agent_administratif(agent_administratif)
	agent_orientation(agent_orientation)
	clarification(clarification)
	hors_perimetre(hors_perimetre)
	synthese(synthese)
	__end__([__end__]):::last
	__start__ --> coordinateur;
	agent_administratif -.-> agent_orientation;
	agent_administratif -.-> agent_pedagogique;
	agent_administratif -.-> synthese;
	agent_orientation -.-> agent_administratif;
	agent_orientation -.-> agent_pedagogique;
	agent_orientation -.-> synthese;
	agent_pedagogique -.-> agent_administratif;
	agent_pedagogique -.-> agent_orientation;
	agent_pedagogique -.-> synthese;
	clarification --> synthese;
	coordinateur -.-> agent_administratif;
	coordinateur -.-> agent_orientation;
	coordinateur -.-> agent_pedagogique;
	coordinateur -.-> clarification;
	coordinateur -.-> hors_perimetre;
	hors_perimetre --> synthese;
	synthese --> __end__;
```

### Rôle de chaque nœud

| Nœud | Collection ChromaDB | Rôle et comportement |
|---|---|---|
| `coordinateur` | — | Classifie l'intention en sortie structurée Pydantic (avec repli JSON pour les modèles locaux), décompose les questions mixtes en sous-questions et s'appuie sur `historique`. |
| `agent_pedagogique` | `agent_pedagogique` | Répond sur les cours (IA/ML, Bases de données/SQL), TD, TP et examens à partir des supports indexés. |
| `agent_administratif` | `agent_administratif` | Répond sur le règlement intérieur, absences, inscriptions, calendrier académique, stages et PFE. |
| `agent_orientation` | `agent_orientation` | Conseille sur les filières (SETP, GIML, TIISE), parcours, doubles diplômes et débouchés métiers. |
| `clarification` | — | Pose une question de précision ciblée lorsque l'intention est `ambigu`. |
| `hors_perimetre` | — | Refuse poliment les requêtes sans lien avec le périmètre universitaire. |
| `synthese` | — | Consolide la ou les réponses (dont la fusion multi-agents pour les questions `mixte`), déduplique les sources, ajuste la confiance et met à jour la mémoire de session (`MemorySaver` + `thread_id`). |

---

## 3. Technologies utilisées et justification

| Brique | Choix retenu | Justification |
|---|---|---|
| **Orchestration** | **LangGraph** (`StateGraph` + `MemorySaver`) | Contrôle déterministe des arêtes conditionnelles, état partagé typé (`AgentState`), gestion native des boucles multi-agents (`mixte`) et persistance par `thread_id`. |
| **Framework LLM** | **LangChain** (`langchain-ollama`, `langchain-google-genai`) | Abstraction unifiée permettant de basculer d'un LLM local (**Ollama** par défaut) vers **Gemini** par simple variable d'environnement. |
| **Embeddings** | **Multilingual E5 (`intfloat/multilingual-e5-small`)** / `bge-m3` | Support natif du français, de l'anglais et de l'arabe, léger sur CPU (~470 Mo) et performant avec préfixes `query:` / `passage:`. |
| **Base vectorielle** | **ChromaDB** | Supporte un mode persistant local (`PersistentClient`) et un mode client-serveur Docker (`HttpClient`), avec isolation stricte en 3 collections distinctes. |
| **Interface** | **Streamlit** | Prototypage rapide d'une interface conversationnelle affichant en direct l'agent choisi, le chemin de routage, la confiance et les sources citées. |
| **Qualité & Packaging** | **uv**, **pytest**, **ruff**, **Pydantic v2** | Typage strict, lint/formatage ultra-rapide, tests automatisés reproductibles et configuration sans secret codé en dur. |

---

## 4. Étapes de réalisation

1. **Architecture & configuration typée (`src/config.py`, `src/state.py`)** : définition des variables d'environnement via `pydantic-settings`, logging structuré JSON, et schéma `AgentState`.
2. **Corpus réaliste & pipeline d'ingestion (`src/utils/generate_demo_pdfs.py`, `src/ingest.py`)** : rédaction de documents PDF multi-pages et Markdown dans `data/`, extraction de pages via `pypdf`, découpage (`chunk_size=800`, `chunk_overlap=150`) et indexation déterministe dans ChromaDB.
3. **Couche RAG & calibrage des seuils (`src/rag/`)** : implémentation de `E5PrefixedEmbeddings` (avec chargement prioritaire depuis le cache local), filtrage par métadonnées (`$and`), et vérification empirique des scores de similarité sur les 3 collections.
4. **Graphe LangGraph (`src/agents/`, `src/graph.py`)** : implémentation du coordinateur (sortie structurée + fallback JSON), factorisation des 3 agents RAG dans un moteur commun sans duplication, gestion des cas mixtes/ambigus/hors-périmètre.
5. **Interface Streamlit (`app/streamlit_app.py`)** : historique de session, boutons d'exemples rapides, badges par agent, chemin de routage et panneau des sources.
6. **Tests, évaluation & conteneurisation (`tests/`, `eval/`, `Dockerfile`, `docker-compose.yml`)** : tests unitaires/intégration avec mocks déterministes, benchmark de 30 questions et stack Docker prête à l'emploi.

---

## 5. Installation et exécution

### Pré-requis
- **Python 3.11+** et **[uv](https://docs.astral.sh/uv/)** (ou `pip`)
- **Ollama** (mode par défaut) ou une clé API **Gemini** (`LLM_PROVIDER=gemini`)
  - Modèles recommandés sous Ollama :
    ```bash
    ollama pull qwen2.5:7b    # ou llama3.1
    # Optionnel si EMBEDDING_PROVIDER=ollama :
    ollama pull bge-m3
    ```

### Exécution locale

```bash
# 1. Cloner le dépôt et installer les dépendances
git clone <url-du-depot>
cd smart-university-agents
uv sync --extra dev

# 2. Configurer l'environnement
cp .env.example .env
# Éditez .env si nécessaire (LLM_PROVIDER=ollama ou gemini)

# 3. (Optionnel) Régénérer les PDF de démonstration et indexer ChromaDB
.venv/Scripts/python -m src.utils.generate_demo_pdfs   # Linux/macOS : .venv/bin/python
.venv/Scripts/python -m src.ingest --reset

# 4. Lancer l'interface Streamlit
.venv/Scripts/streamlit run app/streamlit_app.py
```

### Exécution via Docker Compose

```bash
cp .env.example .env

# Option A : Ollama installé sur la machine hôte
docker compose up --build

# Option B : Lancer aussi le conteneur Ollama intégré
docker compose --profile ollama up --build
```

> **Astuce Docker :** après le premier démarrage, exécutez l'ingestion dans le conteneur `app` pour peupler le service `chromadb` :
> ```bash
> docker compose exec app python -m src.ingest --reset
> ```

### Contrôles qualité et tests

```bash
.venv/Scripts/ruff check .
.venv/Scripts/pytest
```

---

## 6. Utilisation et ajout de documents ENSTAB

### Exemples de questions par agent

- **Agent Pédagogique :** *« Quelle est la différence entre la régularisation L1 (Lasso) et L2 (Ridge) ? »* / *« Quelle est la différence entre WHERE et HAVING en SQL ? »*
- **Agent Administratif :** *« Combien d'absences non justifiées entraînent l'élimination dans un module ? »* / *« Quel est le taux de similitude Turnitin maximal pour le PFE ? »*
- **Agent d'Orientation :** *« Quels sont les modules phares de la filière TIISE et ses débouchés ? »* / *« Quelles conditions pour un double diplôme international ? »*
- **Question Mixte (2 agents) :** *« Quels sont les débouchés de la filière TIISE et à quelles dates ont lieu les soutenances de PFE en juin 2026 ? »*
- **Cas Ambigu :** *« C'est quand la date limite exactement ? »*
- **Hors Périmètre :** *« Quelle est la météo prévue demain à Tunis ? »*

### Déposer vos vrais documents ENSTAB (sans modifier le code)

Déposez vos fichiers `.pdf`, `.md` ou `.txt` dans le sous-dossier correspondant :
- `data/pedagogique/` → collection `agent_pedagogique`
- `data/administratif/` → collection `agent_administratif`
- `data/orientation/` → collection `agent_orientation`

Puis relancez simplement :
```bash
python -m src.ingest --reset
```

---

## 7. Résultats de l'évaluation

### Vérifications exécutées sur le dépôt

| Vérification | Périmètre | Résultat observé |
|---|---|---|
| **Ingestion ChromaDB (`src.ingest --reset`)** | 8 fichiers (PDF + MD), 21 pages/docs | **42 chunks indexés** (`pedagogique`: 17, `administratif`: 13, `orientation`: 12) |
| **Retrieval réel (`intfloat/multilingual-e5-small`)** | 24 questions RAG (28 requêtes par domaine) | **Recall@4 = 28/28 (100 %)** · scores positifs : `0.8387` à `0.9090` |
| **Qualité statique (`ruff check .`)** | `src/`, `app/`, `tests/` | **0 erreur** |
| **Tests automatisés (`pytest`)** | 14 tests (graphe, isolation Chroma, évaluateur) | **14/14 passés** |

### Benchmark bout-en-bout sur 30 questions (`eval/questions.json`)

Le jeu de test complet comporte **30 questions étiquetées** (`7` pédagogique, `7` administratif, `6` orientation, `4` mixtes, `3` ambiguës, `3` hors périmètre). Lancez le script d'évaluation une fois Ollama ou Gemini configuré :

```bash
python -m src.evaluate --questions eval/questions.json --output eval/report.md
```

| Métrique calculée | Description | Cible | Statut (sans LLM actif sur cette machine) |
|---|---|---|---|
| **Précision du routage** | Accord exact intention + agents cibles | ≥ 90 % | *À exécuter avec Ollama / Gemini (`eval/report.md`)* |
| **Ancrage dans les sources** | Présence du fichier attendu dans les sources citées | ≥ 90 % | *Retrieval mesuré à 100 % (28/28)* |
| **Taux de refus / clarifications corrects** | Détection des cas `ambigu` et `hors_perimetre` | ≥ 90 % | *Validé sur mocks (`test_graph_routing.py`)* |
| **Latence moyenne** | Temps de réponse moyen par requête | — | *Mesuré dans `eval/report.md`* |

---

## 8. Captures d'écran et démonstration vidéo

### Interface Streamlit vérifiée

![Interface d'accueil Streamlit — Smart University Agents](docs/screenshots/01_interface_accueil.png)

*(Les collections indexées `17 / 13 / 12 chunks`, la configuration active et les boutons d'exemples rapides sont directement visibles dans la barre latérale.)*

### Régénérer les captures automatiquement

Un script Playwright est fourni pour produire les captures d'écran complètes (y compris avec des réponses LLM en direct) :
```bash
python docs/capture_screenshots.py
```

### Vidéo de démonstration
- 🎬 **Lien de démonstration vidéo :** `[À compléter — lien Loom / YouTube / Drive]`

---

## 9. Limites connues et pistes d'amélioration

- **Calibrage du seuil de similarité selon le modèle d'embeddings :** les mesures réelles avec `intfloat/multilingual-e5-small` montrent des scores cosinus élevés même pour des requêtes hors sujet (`0.789–0.801` contre `0.839–0.909` pour les requêtes pertinentes). Un seuil spécifique au modèle (`0.81` pour E5, `0.45` pour `bge-m3`) ou l'ajout d'un **reranker cross-encoder** (`BAAI/bge-reranker-v2-m3`) renforcerait encore le filtrage anti-hallucination.
- **Évaluation sémantique des réponses (LLM-as-a-Judge) :** `src/evaluate.py` vérifie déjà le routage, la matrice de confusion, l'ancrage dans les sources et les refus ; l'ajout d'un score RAGAS / fidélité sémantique par rapport à `reference_answer` enrichirait le benchmark.
- **Ingestion avancée de PDF complexes :** pour des tableaux denses ou PDF scannés ENSTAB, l'intégration d'un parseur comme `Docling` ou `PyMuPDF` améliorerait l'extraction.
- **Streaming des réponses dans Streamlit :** passage de `graph.invoke(...)` à `graph.stream(..., stream_mode="updates")` pour afficher la progression nœud par nœud en temps réel.

---

## 10. Structure du projet, auteure et licence

```text
smart-university-agents/
├── README.md
├── LICENSE
├── pyproject.toml
├── .env.example
├── .gitignore
├── Dockerfile
├── docker-compose.yml
├── app/
│   ├── __init__.py
│   └── streamlit_app.py          # Interface chat Streamlit + trace de routage & sources
├── src/
│   ├── __init__.py
│   ├── config.py                 # Pydantic Settings + logging structuré JSON
│   ├── state.py                  # Schéma d'état typé AgentState & IntentClassification
│   ├── graph.py                  # Graphe LangGraph + export Mermaid
│   ├── ingest.py                 # Pipeline d'ingestion multi-formats vers ChromaDB
│   ├── evaluate.py               # Évaluation 30 questions + matrice de confusion
│   ├── agents/
│   │   ├── coordinator.py        # Classification d'intention structurée
│   │   ├── rag_agents.py         # Agents spécialisés (pédagogique, administratif, orientation)
│   │   └── special_nodes.py      # Clarification, hors-périmètre, synthèse finale
│   ├── rag/
│   │   ├── llm.py                # Factory LLM (Ollama / Gemini)
│   │   ├── embeddings.py         # Embeddings multilingues (E5 / BGE-M3)
│   │   ├── vectorstore.py        # 3 collections ChromaDB isolées
│   │   └── retriever.py          # Retrieval filtré + seuillage
│   └── utils/
│       └── generate_demo_pdfs.py # Générateur reproductible des PDF de démonstration
├── data/
│   ├── README.md                 # Guide pour déposer vos vrais documents ENSTAB
│   ├── pedagogique/
│   ├── administratif/
│   └── orientation/
├── eval/
│   └── questions.json            # 30 questions étiquetées multi-catégories
├── tests/
│   ├── test_config_and_data.py
│   ├── test_rag_vectorstore.py
│   ├── test_graph_routing.py
│   └── test_evaluate.py
└── docs/
    ├── graph.mmd                 # Diagramme Mermaid exporté du graphe compilé
    ├── capture_screenshots.py    # Script Playwright pour générer les captures
    └── screenshots/
        └── 01_interface_accueil.png
```

- **Auteure :** `[Votre Nom / Prénom]` — Élève-Ingénieure ENSTAB
- **Licence :** [MIT](LICENSE)
