# Rapport d'Évaluation — Smart University Agents

## 1. Synthèse des métriques

| Métrique | Résultat | Cible |
|---|---|---|
| Questions évaluées | **30** | 30 |
| Précision du routage | **96.7%** (29/30) | >= 90.0% |
| Taux de réponses ancrées dans les sources | **91.7%** (22/24) | >= 90.0% |
| Taux de refus / clarifications corrects | **100.0%** (6/6) | >= 90.0% |
| Latence moyenne par requête | **25.815 s** | - |

## 2. Matrice de confusion (Intention attendue vs prédite)

| Attendu \\ Prédit | pedagogique | administratif | orientation | mixte | ambigu | hors_perimetre |
|---|---|---|---|---|---|---|
| **pedagogique** | 7 | 0 | 0 | 0 | 0 | 0 |
| **administratif** | 0 | 7 | 0 | 0 | 0 | 0 |
| **orientation** | 0 | 1 | 5 | 0 | 0 | 0 |
| **mixte** | 0 | 0 | 0 | 4 | 0 | 0 |
| **ambigu** | 0 | 0 | 0 | 0 | 3 | 0 |
| **hors_perimetre** | 0 | 0 | 0 | 0 | 0 | 3 |

## 3. Détail par question

| ID | Attendu | Prédit | Routage | Ancrage | Latence (s) | Sources |
|---|---|---|---|---|---|---|
| Q01 | `pedagogique` | `pedagogique` | OK | OK | 34.862 | cours_intro_ia_ml.pdf, examen_ia_bdd_corrige.md |
| Q02 | `pedagogique` | `pedagogique` | OK | OK | 33.256 | cours_intro_ia_ml.pdf, examen_ia_bdd_corrige.md, td_bases_de_donnees_sql.md |
| Q03 | `pedagogique` | `pedagogique` | OK | OK | 23.730 | cours_intro_ia_ml.pdf, examen_ia_bdd_corrige.md |
| Q04 | `pedagogique` | `pedagogique` | OK | OK | 38.511 | examen_ia_bdd_corrige.md, td_bases_de_donnees_sql.md |
| Q05 | `pedagogique` | `pedagogique` | OK | OK | 28.943 | cours_intro_ia_ml.pdf, examen_ia_bdd_corrige.md, td_bases_de_donnees_sql.md |
| Q06 | `pedagogique` | `pedagogique` | OK | OK | 15.657 | examen_ia_bdd_corrige.md |
| Q07 | `pedagogique` | `pedagogique` | OK | OK | 31.417 | examen_ia_bdd_corrige.md, td_bases_de_donnees_sql.md |
| Q08 | `administratif` | `administratif` | OK | OK | 28.209 | reglement_interieur_etudes.pdf |
| Q09 | `administratif` | `administratif` | OK | OK | 21.730 | reglement_interieur_etudes.pdf |
| Q10 | `administratif` | `administratif` | OK | OK | 43.214 | calendrier_academique_2025_2026.md, guide_stage_pfe.pdf, reglement_interieur_etudes.pdf |
| Q11 | `administratif` | `administratif` | OK | OK | 23.988 | calendrier_academique_2025_2026.md |
| Q12 | `administratif` | `administratif` | OK | OK | 19.601 | calendrier_academique_2025_2026.md, reglement_interieur_etudes.pdf |
| Q13 | `administratif` | `administratif` | OK | OK | 16.542 | calendrier_academique_2025_2026.md, guide_stage_pfe.pdf, reglement_interieur_etudes.pdf |
| Q14 | `administratif` | `administratif` | OK | OK | 31.309 | calendrier_academique_2025_2026.md, guide_stage_pfe.pdf |
| Q15 | `orientation` | `orientation` | OK | KO | 23.957 | catalogue_filieres_enstab.pdf, guide_parcours_debouches.md |
| Q16 | `orientation` | `orientation` | OK | OK | 25.455 | catalogue_filieres_enstab.pdf, guide_parcours_debouches.md |
| Q17 | `orientation` | `orientation` | OK | OK | 33.925 | catalogue_filieres_enstab.pdf, guide_parcours_debouches.md |
| Q18 | `orientation` | `orientation` | OK | OK | 27.112 | catalogue_filieres_enstab.pdf, guide_parcours_debouches.md |
| Q19 | `orientation` | `orientation` | OK | OK | 22.859 | catalogue_filieres_enstab.pdf, guide_parcours_debouches.md |
| Q20 | `orientation` | `administratif` | KO | KO | 18.371 | guide_stage_pfe.pdf, reglement_interieur_etudes.pdf |
| Q21 | `mixte` | `mixte` | OK | OK | 37.280 | calendrier_academique_2025_2026.md, catalogue_filieres_enstab.pdf, guide_parcours_debouches.md, guide_stage_pfe.pdf |
| Q22 | `mixte` | `mixte` | OK | OK | 43.006 | cours_intro_ia_ml.pdf, examen_ia_bdd_corrige.md, reglement_interieur_etudes.pdf |
| Q23 | `mixte` | `mixte` | OK | OK | 62.240 | catalogue_filieres_enstab.pdf, examen_ia_bdd_corrige.md, guide_parcours_debouches.md, td_bases_de_donnees_sql.md |
| Q24 | `mixte` | `mixte` | OK | OK | 28.519 | calendrier_academique_2025_2026.md, guide_parcours_debouches.md, guide_stage_pfe.pdf |
| Q25 | `ambigu` | `ambigu` | OK | N/A | 9.795 | - |
| Q26 | `ambigu` | `ambigu` | OK | N/A | 11.139 | - |
| Q27 | `ambigu` | `ambigu` | OK | N/A | 13.127 | - |
| Q28 | `hors_perimetre` | `hors_perimetre` | OK | N/A | 8.261 | - |
| Q29 | `hors_perimetre` | `hors_perimetre` | OK | N/A | 10.051 | - |
| Q30 | `hors_perimetre` | `hors_perimetre` | OK | N/A | 8.395 | - |
