# Dossier des données sources (`data/`)

Déposez vos documents réels (ex. supports ENSTAB) dans les sous-dossiers correspondant à chaque agent, **sans modifier le code** :

| Sous-dossier | Collection ChromaDB | Types de documents recommandés |
|---|---|---|
| `data/pedagogique/` | `agent_pedagogique` | Supports de cours, polycopiés, fiches TD/TP, sujets et corrigés d'examens |
| `data/administratif/` | `agent_administratif` | Règlement intérieur, calendrier académique, guides de stages et PFE, notes de scolarité |
| `data/orientation/` | `agent_orientation` | Catalogues des filières, fiches parcours, guides des débouchés et doubles diplômes |

## Formats pris en charge
- `.pdf` (avec extraction automatique du numéro de page pour les citations)
- `.md` (Markdown)
- `.txt` (texte brut UTF-8)

## Ré-indexation après ajout de documents
```bash
python -m src.ingest --reset
```
