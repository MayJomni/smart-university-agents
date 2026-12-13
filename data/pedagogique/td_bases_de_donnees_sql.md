# Fiche TD — Bases de Données Relationnelles et SQL

**Établissement :** ENSTAB — Cycle Ingénieur (2e année)  
**Module :** Bases de Données Relationnelles (BDR)  
**Volume horaire :** 21h Cours / 14h TD / 14h TP  

---

## 1. Modélisation Entité-Association et Passage au Relationnel

Le passage du Modèle Conceptuel de Données (MCD / Entité-Association) au Modèle Logique de Données (MLD / relationnel) suit trois règles fondamentales :
1. **Toute entité** devient une table (relation) dont les attributs deviennent les colonnes, et l'identifiant devient la **clé primaire (PK)**.
2. **Association 1:N (un-à-plusieurs)** : la clé primaire du côté « 1 » migre comme **clé étrangère (FK)** dans la table du côté « N ».
3. **Association N:M (plusieurs-à-plusieurs)** : elle devient une **table d'association** ayant pour clé primaire composée les clés étrangères des deux entités reliées, éventuellement complétées par des attributs portés par l'association.

---

## 2. Normalisation et Formes Normales

La normalisation élimine les redondances et les anomalies de mise à jour (insertion, modification, suppression) :

- **1re Forme Normale (1FN)** : chaque attribut est atomique (pas de liste ou groupe répétitif dans une cellule) et la relation possède une clé primaire.
- **2e Forme Normale (2FN)** : la relation est en 1FN et tout attribut non-clé dépend fonctionnellement de **la totalité** de la clé primaire (pas de dépendance partielle).
- **3e Forme Normale (3FN)** : la relation est en 2FN et aucun attribut non-clé ne dépend d'un autre attribut non-clé (pas de dépendance transitive).
- **Forme Normale de Boyce-Codd (BCNF)** : pour toute dépendance fonctionnelle non triviale $X \rightarrow Y$, $X$ doit être une super-clé.

---

## 3. Langage SQL : Requêtes essentielles

### Jointures et agrégations
```sql
SELECT f.nom_filiere, COUNT(e.id_etudiant) AS nb_etudiants, AVG(n.valeur) AS moyenne
FROM etudiants e
INNER JOIN filieres f ON e.id_filiere = f.id_filiere
LEFT JOIN notes n ON e.id_etudiant = n.id_etudiant
WHERE e.annee_etude = 2
GROUP BY f.nom_filiere
HAVING AVG(n.valeur) >= 12.0
ORDER BY moyenne DESC;
```

### Rappel sur `WHERE` vs `HAVING`
- `WHERE` filtre les **lignes individuelles** avant le regroupement (`GROUP BY`).
- `HAVING` filtre les **groupes** après le calcul des fonctions d'agrégation (`COUNT`, `SUM`, `AVG`, `MAX`, `MIN`).

### Index et performance
Un index **B-Tree** accélère les recherches par égalité (`=`) et par intervalle (`BETWEEN`, `>`, `<`), au prix d'un léger surcoût lors des opérations d'écriture (`INSERT`, `UPDATE`, `DELETE`).

---

## 4. Transactions et Propriétés ACID

Une transaction garantit l'exécution fiable d'un ensemble d'opérations SQL selon les 4 propriétés **ACID** :
- **Atomicité** : tout réussit (`COMMIT`) ou tout est annulé (`ROLLBACK`).
- **Cohérence (Consistency)** : la base passe d'un état valide à un autre état valide (respect des contraintes d'intégrité).
- **Isolation** : l'exécution concurrente de transactions n'interfère pas avec leur résultat (niveaux : `READ COMMITTED`, `REPEATABLE READ`, `SERIALIZABLE`).
- **Durabilité** : une fois validée (`COMMIT`), la transaction persiste même en cas de panne système (journaux WAL).
