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
    ollama pull llama3.1:8b    # ou qwen2.5:7b
    # Optionnel si EMBEDDING_PROVIDER=ollama :
    ollama pull bge-m3
    ```

### Exécution locale

```bash
# 1. Cloner le dépôt et installer les dépendances
git clone https://github.com/MayJomni/smart-university-agents.git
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

### Vérifications techniques et benchmark Retrieval (ChromaDB)

| Vérification | Périmètre | Résultat observé |
|---|---|---|
| **Ingestion ChromaDB (`src.ingest --reset`)** | 12 fichiers ENSTAB (PDF + MD), 25 pages/docs | **80 chunks indexés** (`pedagogique`: 34, `administratif`: 22, `orientation`: 24) |
| **Retrieval réel (`eval/retrieval_report.md`)** | 24 questions RAG (28 requêtes par domaine) | **Recall@3 = 100,0 % (28/28)** · **MRR = 0,9643** · latence **154,2 ms** |
| **Qualité statique (`ruff check` & `format`)** | `src/`, `app/`, `tests/` | **0 erreur** |
| **Tests automatisés (`pytest`)** | 24 tests (graphe, ChromaDB, santé, cache LLM, évaluateur) | **24/24 passés** |

### Évaluation bout-en-bout sur 30 questions (`llama3.1:8b` + `intfloat/multilingual-e5-small`)

Exécutée via `python -m src.evaluate --questions eval/questions.json --output eval/report.md` (rapport détaillé dans [`eval/report.md`](eval/report.md)) :

| Métrique | Résultat mesuré | Cible | Statut |
|---|---|---|---|
| **Questions évaluées** | **30** | 30 | ✅ |
| **Précision du routage** | **96,7 %** (29/30) | ≥ 90,0 % | ✅ |
| **Taux de réponses ancrées dans les sources** | **91,7 %** (22/24) | ≥ 90,0 % | ✅ |
| **Taux de refus / clarifications corrects** | **100,0 %** (6/6) | ≥ 90,0 % | ✅ |
| **Latence moyenne par requête** | **25,815 s** | — | ℹ️ Ollama local |

#### Matrice de confusion (Intention attendue vs prédite)

| Attendu \\ Prédit | `pedagogique` | `administratif` | `orientation` | `mixte` | `ambigu` | `hors_perimetre` |
|---|---|---|---|---|---|---|
| **`pedagogique`** | **7** | 0 | 0 | 0 | 0 | 0 |
| **`administratif`** | 0 | **7** | 0 | 0 | 0 | 0 |
| **`orientation`** | 0 | 1 | **5** | 0 | 0 | 0 |
| **`mixte`** | 0 | 0 | 0 | **4** | 0 | 0 |
| **`ambigu`** | 0 | 0 | 0 | 0 | **3** | 0 |
| **`hors_perimetre`** | 0 | 0 | 0 | 0 | 0 | **3** |

---

## 8. Captures d'écran et démonstration vidéo

### Interface d'accueil et état des collections
![Interface d'accueil Streamlit — Smart University Agents](docs/screenshots/01_interface_accueil.png)

### Mode Aperçu RAG (recherche ChromaDB & sources dépliées sans LLM)
![Aperçu RAG sans LLM et sources citées](docs/screenshots/02_reponse_rag_sources.png)

### Réponse Multi-Agents en direct (`llama3.1:8b` — question mixte + garde-fou « Je ne sais pas »)
![Réponse Multi-Agents en direct sur question mixte](docs/screenshots/03_reponse_mixte_llm.png)

### Corpus ENSTAB enrichi (80 chunks) & suivi temps réel dans Streamlit
![Réponse ENSTAB orientation clubs et départements](docs/screenshots/04_enstab_streaming_ui.png)

### Régénérer les captures automatiquement

Un script Playwright est fourni pour produire les captures d'écran complètes :
```bash
python docs/capture_screenshots.py
```

### Vidéo de démonstration
- 🎬 **Vidéo de démonstration complète (MP4, 2 min 56 s — H.264 1280×760) :** [`docs/demo/smart_university_agents_demo.mp4`](docs/demo/smart_university_agents_demo.mp4)
- *(Reproductible via `python docs/record_demo_video.py` — montre l'onglet Architecture & Évaluation sur 80 chunks, une question ENSTAB sur les départements/filières/clubs avec streaming en direct et sources citées, une question mixte multi-agents, une clarification et un refus hors périmètre).*

---

## 9. Limites connues et pistes d'amélioration

- **Latence d'inférence locale :** sur CPU/GPU grand public, un modèle 8B local (`llama3.1:8b`) réalise 2 appels LLM par requête simple (~23–28 s au total avec `OLLAMA_NUM_CTX=2048`, `OLLAMA_KEEP_ALIVE=15m`, `max_tokens=160` côté coordinateur et affichage en direct nœud par nœud dans Streamlit). Pour obtenir des réponses en **1 à 3 secondes**, configurez `LLM_PROVIDER=gemini` (`gemini-2.5-flash`) dans `.env` ou utilisez un modèle Ollama 3B (`qwen2.5:3b` / `llama3.2:3b`).
- **Calibrage du seuil de similarité selon le modèle d'embeddings :** les mesures réelles avec `intfloat/multilingual-e5-small` montrent des scores cosinus élevés même pour des requêtes hors sujet (`0.789–0.834` contre `0.839–0.909` pour les requêtes pertinentes). Un seuil spécifique au modèle (`0.84` pour E5, `0.45` pour `bge-m3`) ou l'ajout d'un **reranker cross-encoder** (`BAAI/bge-reranker-v2-m3`) renforcerait encore le filtrage anti-hallucination.
- **Évaluation sémantique des réponses (LLM-as-a-Judge) :** `src/evaluate.py` vérifie déjà le routage, la matrice de confusion, l'ancrage dans les sources et les refus ; l'ajout d'un score RAGAS / fidélité sémantique par rapport à `reference_answer` enrichirait le benchmark.
- **Ingestion avancée de PDF complexes :** pour des tableaux denses ou PDF scannés ENSTAB, l'intégration d'un parseur comme `Docling` ou `PyMuPDF` améliorerait l'extraction.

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
│   │   ├── retriever.py          # Retrieval filtré + repli + seuillage
│   │   └── health.py             # Diagnostic santé LLM / ChromaDB
│   └── utils/
│       └── generate_demo_pdfs.py # Générateur reproductible des PDF de démonstration
├── .github/workflows/
│   └── ci.yml                    # Pipeline CI (ruff + pytest)
├── data/
│   ├── README.md                 # Guide pour déposer vos vrais documents ENSTAB
│   ├── pedagogique/
│   ├── administratif/
│   └── orientation/
├── eval/
│   ├── questions.json            # 30 questions étiquetées multi-catégories
│   ├── report.md                 # Rapport complet (Ollama llama3.1:8b)
│   └── retrieval_report.md       # Benchmark couche ChromaDB seule
├── tests/
│   ├── test_config_and_data.py
│   ├── test_rag_vectorstore.py
│   ├── test_graph_routing.py
│   ├── test_evaluate.py
│   └── test_health_and_retrieval_eval.py
└── docs/
    ├── graph.mmd                 # Diagramme Mermaid exporté du graphe compilé
    ├── capture_screenshots.py    # Script Playwright pour générer les captures
    ├── record_demo_video.py      # Script Playwright + FFmpeg pour enregistrer la démo MP4
    ├── demo/
    │   └── smart_university_agents_demo.mp4
    └── screenshots/
        ├── 01_interface_accueil.png
        ├── 02_reponse_rag_sources.png
        ├── 03_reponse_mixte_llm.png
        └── 04_enstab_streaming_ui.png
```

- **Auteure :** **May Jomni** — Élève-Ingénieure ENSTAB ([GitHub](https://github.com/MayJomni))
- **Dépôt :** [MayJomni/smart-university-agents](https://github.com/MayJomni/smart-university-agents)
- **Licence :** [MIT](LICENSE)
