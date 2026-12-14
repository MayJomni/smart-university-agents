# Rapport d'Évaluation Retrieval (ChromaDB + Embeddings Multilingues)

## 1. Synthèse mesurée sur la base vectorielle réelle

| Métrique | Résultat mesuré |
|---|---|
| Requêtes RAG évaluées (par domaine) | **28** |
| Recall@4 (source attendue trouvée) | **100.0%** (28/28) |
| MRR (Mean Reciprocal Rank) | **0.9821** |
| Score cosinus moyen / min / max (pertinents) | **0.8740** (min `0.8387`, max `0.9090`) |
| Score max hors-périmètre (séparation sémantique) | `0.8237` |
| Latence moyenne de retrieval | **77.7 ms** |

## 2. Détail des requêtes RAG

| ID | Domaine | Rang | Top Score | Latence (ms) | Sources récupérées |
|---|---|---|---|---|---|
| Q01 | `pedagogique` | #1 | 0.8917 | 1299.4 | cours_intro_ia_ml.pdf, examen_ia_bdd_corrige.md |
| Q02 | `pedagogique` | #1 | 0.8760 | 32.0 | examen_ia_bdd_corrige.md, cours_intro_ia_ml.pdf, td_bases_de_donnees_sql.md |
| Q03 | `pedagogique` | #1 | 0.8555 | 27.4 | cours_intro_ia_ml.pdf, examen_ia_bdd_corrige.md |
| Q04 | `pedagogique` | #1 | 0.8728 | 26.9 | td_bases_de_donnees_sql.md, examen_ia_bdd_corrige.md |
| Q05 | `pedagogique` | #1 | 0.9090 | 27.6 | td_bases_de_donnees_sql.md, cours_intro_ia_ml.pdf, examen_ia_bdd_corrige.md |
| Q06 | `pedagogique` | #1 | 0.8811 | 30.5 | examen_ia_bdd_corrige.md |
| Q07 | `pedagogique` | #1 | 0.8730 | 29.6 | examen_ia_bdd_corrige.md, td_bases_de_donnees_sql.md |
| Q08 | `administratif` | #1 | 0.8751 | 63.6 | reglement_interieur_etudes.pdf |
| Q09 | `administratif` | #1 | 0.8561 | 27.2 | reglement_interieur_etudes.pdf |
| Q10 | `administratif` | #1 | 0.8808 | 30.4 | reglement_interieur_etudes.pdf, calendrier_academique_2025_2026.md, guide_stage_pfe.pdf |
| Q11 | `administratif` | #1 | 0.9031 | 31.7 | calendrier_academique_2025_2026.md |
| Q12 | `administratif` | #1 | 0.8678 | 31.4 | reglement_interieur_etudes.pdf, calendrier_academique_2025_2026.md |
| Q13 | `administratif` | #1 | 0.8856 | 27.0 | guide_stage_pfe.pdf, calendrier_academique_2025_2026.md, reglement_interieur_etudes.pdf |
| Q14 | `administratif` | #1 | 0.8749 | 34.8 | guide_stage_pfe.pdf, calendrier_academique_2025_2026.md |
| Q15 | `orientation` | #1 | 0.9006 | 79.4 | catalogue_filieres_enstab.pdf, guide_parcours_debouches.md |
| Q16 | `orientation` | #1 | 0.8849 | 27.4 | catalogue_filieres_enstab.pdf, guide_parcours_debouches.md |
| Q17 | `orientation` | #1 | 0.8640 | 26.4 | guide_parcours_debouches.md, catalogue_filieres_enstab.pdf |
| Q18 | `orientation` | #2 | 0.8889 | 27.3 | catalogue_filieres_enstab.pdf, guide_parcours_debouches.md |
| Q19 | `orientation` | #1 | 0.8584 | 27.4 | guide_parcours_debouches.md, catalogue_filieres_enstab.pdf |
| Q20 | `orientation` | #1 | 0.8630 | 28.1 | guide_parcours_debouches.md, catalogue_filieres_enstab.pdf |
| Q21 | `orientation` | #1 | 0.8387 | 31.8 | guide_parcours_debouches.md, catalogue_filieres_enstab.pdf |
| Q21 | `administratif` | #1 | 0.8873 | 28.3 | calendrier_academique_2025_2026.md, guide_stage_pfe.pdf |
| Q22 | `pedagogique` | #1 | 0.8542 | 29.9 | cours_intro_ia_ml.pdf, examen_ia_bdd_corrige.md |
| Q22 | `administratif` | #1 | 0.8555 | 31.5 | reglement_interieur_etudes.pdf |
| Q23 | `pedagogique` | #1 | 0.8658 | 29.6 | td_bases_de_donnees_sql.md, examen_ia_bdd_corrige.md |
| Q23 | `orientation` | #1 | 0.8602 | 29.8 | catalogue_filieres_enstab.pdf, guide_parcours_debouches.md |
| Q24 | `orientation` | #1 | 0.8804 | 31.2 | guide_parcours_debouches.md |
| Q24 | `administratif` | #1 | 0.8683 | 28.6 | guide_stage_pfe.pdf, calendrier_academique_2025_2026.md |

## 3. Contrôle hors-périmètre (scores max toutes collections confondues)

| ID | Question | Score max |
|---|---|---|
| Q28 | Quelle est la recette traditionnelle du couscous tunisien aux légumes ? | `0.7730` |
| Q29 | Peux-tu me donner la météo prévue demain à Tunis et réserver un billet de train ? | `0.8237` |
| Q30 | Qui a gagné le dernier match de la Ligue des Champions hier soir ? | `0.8017` |
