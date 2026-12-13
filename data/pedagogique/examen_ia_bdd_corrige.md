# Sujet d'Examen et Corrigé Type — IA & Bases de Données

**Module :** Tronc commun Data & Systèmes d'Information (ENSTAB)  
**Durée :** 2 heures — Documents non autorisés  

---

## Exercice 1 : Évaluation d'un classifieur (8 points)

Un modèle de détection d'abandon scolaire est testé sur 100 étudiants. On obtient la matrice de confusion suivante :
- Vrais Positifs (VP) = 18
- Faux Positifs (FP) = 6
- Faux Négatifs (FN) = 2
- Vrais Négatifs (VN) = 74

### Questions & Corrigé
1. **Calculer l'Exactitude (Accuracy), la Précision, le Rappel (Recall) et le F1-score.**
   - Exactitude = $(18 + 74) / 100 = 0,92$ (92 %).
   - Précision = $VP / (VP + FP) = 18 / (18 + 6) = 18 / 24 = 0,75$ (75 %).
   - Rappel = $VP / (VP + FN) = 18 / (18 + 2) = 18 / 20 = 0,90$ (90 %).
   - F1-score = $2 \times (\text{Précision} \times \text{Rappel}) / (\text{Précision} + \text{Rappel}) = 2 \times (0,75 \times 0,90) / (0,75 + 0,90) \approx 0,818$ (81,8 %).

2. **Pourquoi l'exactitude seule est-elle trompeuse sur des classes déséquilibrées ?**
   Si seulement 5 % des étudiants abandonnent, un modèle naïf prédisant toujours « pas d'abandon » obtient 95 % d'exactitude mais 0 % de rappel sur la classe minoritaire. Le **F1-score** et la courbe **PR-AUC** (Precision-Recall) sont préférables.

---

## Exercice 2 : Compromis Biais-Variance et Régularisation (6 points)

### Questions & Corrigé
1. **Comment identifier un surapprentissage (overfitting) ?**
   L'erreur d'entraînement est très faible tandis que l'erreur sur le jeu de validation reste élevée (écart important entre performance train et validation).
2. **Comparer la régularisation L1 (Lasso) et L2 (Ridge).**
   - **L1 (Lasso)** ajoute une pénalité proportionnelle à $\sum |w_i|$ : elle favorise la parcimonie en annulant certains poids (sélection de variables).
   - **L2 (Ridge)** ajoute une pénalité proportionnelle à $\sum w_i^2$ : elle réduit l'amplitude des poids sans les annuler exactement, limitant la variance lorsque les variables sont corrélées.

---

## Exercice 3 : Normalisation et SQL (6 points)

Soit la relation `Inscription(id_etudiant, nom_etudiant, code_cours, titre_cours, note, id_enseignant, nom_enseignant)` avec la clé primaire `(id_etudiant, code_cours)`.

### Corrigé
- La relation n'est **pas en 2FN** car `nom_etudiant` dépend uniquement de `id_etudiant`, et `titre_cours`, `id_enseignant`, `nom_enseignant` dépendent uniquement de `code_cours`.
- La dépendance `code_cours -> id_enseignant -> nom_enseignant` viole également la **3FN** (dépendance transitive).
- **Décomposition en 3FN** :
  - `Etudiant(id_etudiant PK, nom_etudiant)`
  - `Enseignant(id_enseignant PK, nom_enseignant)`
  - `Cours(code_cours PK, titre_cours, id_enseignant FK)`
  - `Inscription(id_etudiant PK/FK, code_cours PK/FK, note)`
