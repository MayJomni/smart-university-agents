# Rapport d'Évaluation Retrieval (ChromaDB + Embeddings Multilingues)

## 1. Synthèse mesurée sur la base vectorielle réelle

| Métrique | Résultat mesuré |
|---|---|
| Requêtes RAG évaluées (par domaine) | **28** |
| Recall@4 (source attendue trouvée) | **100.0%** (28/28) |
| MRR (Mean Reciprocal Rank) | **0.9643** |
| Score cosinus moyen / min / max (pertinents) | **0.8744** (min `0.8387`, max `0.9090`) |
| Score max hors-périmètre (séparation sémantique) | `0.8345` |
| Latence moyenne de retrieval | **154.2 ms** |

## 2. Détail des requêtes RAG

| ID | Domaine | Rang | Top Score | Latence (ms) | Sources récupérées |
|---|---|---|---|---|---|
| Q01 | `pedagogique` | #1 | 0.8917 | 366.9 | cours_intro_ia_ml.pdf, programme_tronc_commun_ta_enstab.md, examen_ia_bdd_corrige.md |
| Q02 | `pedagogique` | #1 | 0.8760 | 141.7 | examen_ia_bdd_corrige.md, cours_intro_ia_ml.pdf |
| Q03 | `pedagogique` | #1 | 0.8555 | 131.2 | cours_intro_ia_ml.pdf, examen_ia_bdd_corrige.md |
| Q04 | `pedagogique` | #1 | 0.8728 | 146.2 | td_bases_de_donnees_sql.md, examen_ia_bdd_corrige.md |
| Q05 | `pedagogique` | #1 | 0.9090 | 140.3 | td_bases_de_donnees_sql.md, cours_intro_ia_ml.pdf |
| Q06 | `pedagogique` | #1 | 0.8811 | 150.7 | examen_ia_bdd_corrige.md |
| Q07 | `pedagogique` | #1 | 0.8730 | 152.9 | examen_ia_bdd_corrige.md, td_bases_de_donnees_sql.md |
| Q08 | `administratif` | #1 | 0.8751 | 204.2 | reglement_interieur_etudes.pdf |
| Q09 | `administratif` | #1 | 0.8561 | 134.4 | reglement_interieur_etudes.pdf |
| Q10 | `administratif` | #1 | 0.8808 | 134.2 | reglement_interieur_etudes.pdf, vie_etudiante_services_campus_enstab.md, calendrier_academique_2025_2026.md |
| Q11 | `administratif` | #1 | 0.9031 | 152.1 | calendrier_academique_2025_2026.md |
| Q12 | `administratif` | #1 | 0.8678 | 142.6 | reglement_interieur_etudes.pdf, calendrier_academique_2025_2026.md |
| Q13 | `administratif` | #1 | 0.8856 | 143.0 | guide_stage_pfe.pdf, calendrier_academique_2025_2026.md, vie_etudiante_services_campus_enstab.md |
| Q14 | `administratif` | #1 | 0.8749 | 152.2 | guide_stage_pfe.pdf, calendrier_academique_2025_2026.md |
| Q15 | `orientation` | #1 | 0.9006 | 190.1 | catalogue_filieres_enstab.pdf, guide_parcours_debouches.md, presentation_enstab_borj_cedria.md |
| Q16 | `orientation` | #1 | 0.8849 | 128.7 | catalogue_filieres_enstab.pdf, guide_parcours_debouches.md, presentation_enstab_borj_cedria.md |
| Q17 | `orientation` | #1 | 0.8640 | 135.6 | guide_parcours_debouches.md, presentation_enstab_borj_cedria.md |
| Q18 | `orientation` | #2 | 0.8889 | 136.2 | catalogue_filieres_enstab.pdf, guide_parcours_debouches.md |
| Q19 | `orientation` | #2 | 0.8699 | 140.4 | presentation_enstab_borj_cedria.md, guide_parcours_debouches.md, catalogue_filieres_enstab.pdf |
| Q20 | `orientation` | #1 | 0.8630 | 147.6 | guide_parcours_debouches.md, presentation_enstab_borj_cedria.md, catalogue_filieres_enstab.pdf |
| Q21 | `orientation` | #1 | 0.8387 | 164.7 | guide_parcours_debouches.md, presentation_enstab_borj_cedria.md |
| Q21 | `administratif` | #1 | 0.8873 | 146.5 | calendrier_academique_2025_2026.md |
| Q22 | `pedagogique` | #1 | 0.8542 | 138.0 | cours_intro_ia_ml.pdf, examen_ia_bdd_corrige.md |
| Q22 | `administratif` | #1 | 0.8555 | 140.5 | reglement_interieur_etudes.pdf, vie_etudiante_services_campus_enstab.md |
| Q23 | `pedagogique` | #1 | 0.8658 | 143.9 | td_bases_de_donnees_sql.md, examen_ia_bdd_corrige.md, programme_tronc_commun_ta_enstab.md |
| Q23 | `orientation` | #1 | 0.8602 | 141.1 | catalogue_filieres_enstab.pdf, guide_parcours_debouches.md |
| Q24 | `orientation` | #1 | 0.8804 | 139.0 | guide_parcours_debouches.md |
| Q24 | `administratif` | #1 | 0.8683 | 132.2 | guide_stage_pfe.pdf, calendrier_academique_2025_2026.md |

## 3. Contrôle hors-périmètre (scores max toutes collections confondues)

| ID | Question | Score max |
|---|---|---|
| Q28 | Quelle est la recette traditionnelle du couscous tunisien aux légumes ? | `0.7852` |
| Q29 | Peux-tu me donner la météo prévue demain à Tunis et réserver un billet de train ? | `0.8345` |
| Q30 | Qui a gagné le dernier match de la Ligue des Champions hier soir ? | `0.8071` |
