"""Générateur des documents PDF de démonstration réalistes pour les 3 domaines."""

from __future__ import annotations

from pathlib import Path

from fpdf import FPDF


class UniversityPDF(FPDF):
    """PDF institutionnel simple avec en-tête et numérotation de page."""

    def __init__(self, doc_title: str) -> None:
        super().__init__()
        self.doc_title = doc_title
        self.set_auto_page_break(auto=True, margin=18)

    def header(self) -> None:
        self.set_font("Helvetica", "B", 9)
        self.set_text_color(90, 90, 90)
        self.cell(0, 8, _latin1_safe(f"ENSTAB - {self.doc_title}"), align="L")
        self.ln(6)
        self.set_draw_color(180, 180, 180)
        self.line(10, self.get_y(), 200, self.get_y())
        self.ln(4)

    def footer(self) -> None:
        self.set_y(-14)
        self.set_font("Helvetica", "I", 8)
        self.set_text_color(110, 110, 110)
        self.cell(0, 10, f"Page {self.page_no()}/{{nb}}", align="C")

    def add_section(self, heading: str, body: str) -> None:
        self.set_font("Helvetica", "B", 12)
        self.set_text_color(20, 50, 95)
        self.multi_cell(0, 7, _latin1_safe(heading))
        self.ln(2)
        self.set_font("Helvetica", "", 10)
        self.set_text_color(30, 30, 30)
        self.multi_cell(0, 5.5, _latin1_safe(body))
        self.ln(4)


def _latin1_safe(text: str) -> str:
    """Remplace les caractères Unicode hors Latin-1 pour les polices standard FPDF."""
    replacements = {
        "—": "-",
        "–": "-",
        "’": "'",
        "‘": "'",
        "“": '"',
        "”": '"',
        "«": '"',
        "»": '"',
        "…": "...",
        "≥": ">=",
        "≤": "<=",
        "→": "->",
        "•": "-",
        "€": "EUR",
        "\u00a0": " ",
    }
    for src, dst in replacements.items():
        text = text.replace(src, dst)
    return text.encode("latin-1", errors="replace").decode("latin-1")


def _write_pdf(output_path: Path, title: str, pages: list[list[tuple[str, str]]]) -> None:
    """Construit un PDF multi-pages à partir d'une liste de pages (sections titre/corps)."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    pdf = UniversityPDF(title)
    pdf.alias_nb_pages()
    for page_sections in pages:
        pdf.add_page()
        for heading, body in page_sections:
            pdf.add_section(heading, body)
    pdf.output(str(output_path))


def generate_all_demo_pdfs(data_dir: Path = Path("data")) -> list[Path]:
    """Génère l'ensemble des PDF de démonstration dans `data/` et retourne leurs chemins."""
    created: list[Path] = []

    # 1. Cours Introduction à l'IA et Machine Learning (5 pages)
    cours_pages = [
        [
            (
                "Chapitre 1 : Syllabus du module Introduction à l'IA et Machine Learning",
                "Établissement : ENSTAB - Cycle Ingénieur, 2e année, Semestre 1.\n"
                "Crédits ECTS : 4 crédits. Volume horaire : 21h Cours magistral, 14h TD, 10.5h TP.\n"
                "Modalités d'évaluation : 20% Contrôle continu et TP notés, 30% Devoir Surveillé (DS), "
                "50% Examen final écrit de 2 heures.\n"
                "Objectifs pédagogiques : maîtriser les fondements de l'apprentissage automatique "
                "(supervisé et non supervisé), évaluer rigoureusement un modèle, concevoir un réseau "
                "de neurones simple et comprendre l'architecture des systèmes RAG modernes.",
            ),
        ],
        [
            (
                "Chapitre 2 : Apprentissage Supervisé et Non Supervisé",
                "L'apprentissage supervisé repose sur des couples (X, y) étiquetés :\n"
                "- Régression (variable cible continue) : régression linéaire, fonction de coût MSE "
                "(Mean Squared Error), optimisation par descente de gradient (batch, stochastique SGD, mini-batch).\n"
                "- Classification (variable cible discrète) : régression logistique, k-plus proches voisins (k-NN), "
                "arbres de décision (critères Gini et Entropie), forêts aléatoires (Random Forest) et SVM.\n"
                "L'apprentissage non supervisé explore des données sans étiquettes : clustering par K-Means, "
                "CAH, DBSCAN, et réduction de dimension par ACP (Analyse en Composantes Principales / PCA).",
            ),
        ],
        [
            (
                "Chapitre 3 : Évaluation des Modèles et Régularisation",
                "Pour éviter le surapprentissage (overfitting) — lorsque le modèle mémorise le bruit des "
                "données d'entraînement et généralise mal — on sépare le jeu de données en ensembles "
                "train / validation / test (typiquement 70% / 15% / 15%) ou on applique une validation "
                "croisée à k plis (k-fold cross-validation, k=5 ou 10).\n"
                "Métriques de classification : Exactitude (Accuracy), Précision = VP/(VP+FP), "
                "Rappel = VP/(VP+FN), F1-score = moyenne harmonique de la précision et du rappel, et aire ROC-AUC.\n"
                "Régularisation : L1 (Lasso) produit des poids parcimonieux (sélection de variables) ; "
                "L2 (Ridge) réduit la norme des poids et stabilise la variance.",
            ),
        ],
        [
            (
                "Chapitre 4 : Réseaux de Neurones et Deep Learning",
                "Un perceptron multicouche (MLP) enchaîne des couches denses avec des fonctions d'activation "
                "non linéaires : ReLU f(x)=max(0,x) pour les couches cachées, Sigmoïde pour la classification "
                "binaire et Softmax pour la classification multi-classes.\n"
                "L'entraînement s'effectue par rétropropagation du gradient (backpropagation) associée à "
                "l'optimiseur Adam. Pour limiter le surapprentissage dans les réseaux profonds, on utilise "
                "le Dropout (désactivation aléatoire de neurones pendant l'entraînement), la Batch Normalization "
                "et l'arrêt précoce (Early Stopping).",
            ),
        ],
        [
            (
                "Chapitre 5 : Grands Modèles de Langage (LLM), RAG et Éthique",
                "Les LLM reposent sur l'architecture Transformer (mécanisme d'attention auto-référentielle). "
                "Le RAG (Retrieval-Augmented Generation) réduit les hallucinations en injectant dans le "
                "prompt des passages vérifiés issus d'une base vectorielle (ChromaDB, FAISS).\n"
                "Enjeux éthiques : audit des biais algorithmiques dans les données d'entraînement, "
                "explicabilité des décisions (méthodes SHAP et LIME), sobriété énergétique des modèles "
                "et respect de la confidentialité (RGPD / anonymisation).",
            ),
        ],
    ]
    p1 = data_dir / "pedagogique" / "cours_intro_ia_ml.pdf"
    _write_pdf(p1, "Cours Introduction à l'IA et Machine Learning", cours_pages)
    created.append(p1)

    # 2. Règlement intérieur des études (4 pages)
    reglement_pages = [
        [
            (
                "Article 1 : Assiduité, Absences et Justificatifs",
                "La présence aux séances de travaux dirigés (TD), travaux pratiques (TP) et devoirs "
                "surveillés est strictement obligatoire à l'ENSTAB.\n"
                "Seuil d'élimination : tout étudiant cumulant 3 absences non justifiées dans un même module, "
                "ou dépassant 20% d'absences par rapport au volume horaire total du module, est déclaré "
                "éliminé pour ce module et ne peut se présenter à la session principale d'examen.\n"
                "Dépôt des justificatifs : tout certificat médical ou justificatif officiel doit être "
                "déposé au service de la scolarité dans un délai maximum de 48 heures ouvrables suivant "
                "la reprise des cours.",
            ),
        ],
        [
            (
                "Article 2 : Régime des Examens, Passage et Rattrapage",
                "Chaque unité d'enseignement (UE) est évaluée selon le régime mixte (contrôle continu, "
                "DS et examen final). La note minimale requise pour valider une matière sans compensation "
                "est de 10/20. Toute note inférieure à 6/20 dans un module fondamental est éliminatoire et "
                "bloque la compensation au sein de l'UE.\n"
                "Le passage en année supérieure exige une moyenne générale annuelle >= 10/20 et la validation "
                "d'au moins 48 crédits ECTS sur 60 (avec rattrapage obligatoire des crédits manquants).\n"
                "La session de rattrapage est ouverte aux étudiants ajournés ou justifiant d'une absence "
                "autorisée. La fraude ou tentative de fraude lors d'un examen entraîne un zéro immédiat et "
                "la convocation devant le conseil de discipline (sanctions allant jusqu'à l'exclusion).",
            ),
        ],
        [
            (
                "Article 3 : Inscriptions et Services de Scolarité",
                "L'inscription administrative annuelle est obligatoire avant le 30 septembre. Elle conditionne "
                "la délivrance de la carte d'étudiant, l'accès aux plateformes numériques et l'inscription "
                "aux examens.\n"
                "Documents administratifs (attestation de scolarité, relevé de notes certifié, attestation "
                "de réussite) : la demande s'effectue via le portail étudiant ou au guichet de la scolarité. "
                "Le délai standard de délivrance est de 72 heures ouvrables.\n"
                "Horaires d'ouverture du guichet scolarité : du lundi au vendredi de 08h30 à 12h30 et "
                "de 13h30 à 16h00.",
            ),
        ],
        [
            (
                "Article 4 : Discipline, Mobilité et Report d'Année",
                "Le respect de la charte informatique et des règles de sécurité en laboratoire est exigé "
                "de tous les élèves-ingénieurs.\n"
                "Report d'année / césure : un étudiant peut solliciter un report d'inscription ou une année "
                "de césure pour raison médicale grave, projet entrepreneurial ou mobilité internationale. "
                "La demande écrite et motivée doit être adressée à la Direction des Études avant le 15 octobre.",
            ),
        ],
    ]
    p2 = data_dir / "administratif" / "reglement_interieur_etudes.pdf"
    _write_pdf(p2, "Règlement Intérieur des Études", reglement_pages)
    created.append(p2)

    # 3. Guide des stages et PFE (4 pages)
    stage_pages = [
        [
            (
                "Section 1 : Typologie des Stages Obligatoires à l'ENSTAB",
                "Le cursus d'ingénieur comporte trois stages obligatoires :\n"
                "1. Stage d'initiation (1re année) : durée minimale de 4 semaines entre juillet et août. "
                "Objectif : découvrir le fonctionnement d'une entreprise et son organisation opérationnelle.\n"
                "2. Stage technicien / ingénieur adjoint (2e année) : durée de 6 à 8 semaines en juillet-août. "
                "Objectif : participer à un projet technique encadré en milieu industriel ou R&D.\n"
                "3. Projet de Fin d'Études - PFE (3e année) : durée de 4 à 6 mois (de février à juin), "
                "validé par 30 crédits ECTS. Le PFE constitue l'aboutissement de la formation d'ingénieur.",
            ),
        ],
        [
            (
                "Section 2 : Convention de Stage et Procédure Administrative",
                "Aucun stage ne peut débuter sans convention tripartite signée par l'étudiant, l'organisme "
                "d'accueil et la Direction des Stages de l'ENSTAB.\n"
                "Délai de dépôt : le dossier complet (fiche sujet validée + convention signée en 3 exemplaires "
                "+ attestation d'assurance responsabilité civile) doit être remis au service des stages au "
                "moins 15 jours calendaires avant la date de début du stage.\n"
                "Chaque étudiant en PFE bénéficie d'un double encadrement : un tuteur académique (enseignant "
                "de l'ENSTAB) et un maître de stage industriel.",
            ),
        ],
        [
            (
                "Section 3 : Livrables, Format du Rapport PFE et Anti-Plagiat",
                "Le rapport final de PFE doit comporter entre 50 et 80 pages (hors annexes), rédigé en "
                "français ou en anglais, avec police Times New Roman 12 ou Calibri 11, interligne 1.5, et "
                "bibliographie au format IEEE.\n"
                "Dépôt du manuscrit : la version PDF approuvée par les deux encadrants doit être déposée "
                "sur la plateforme au plus tard 10 jours avant la soutenance.\n"
                "Contrôle anti-plagiat : tout rapport est soumis à l'outil Turnitin ; le taux de similitude "
                "global doit impérativement être inférieur à 15% (hors bibliographie).",
            ),
        ],
        [
            (
                "Section 4 : Soutenance PFE et Grille d'Évaluation",
                "La soutenance se déroule devant un jury composé de 3 membres : un président de jury, "
                "un rapporteur (examinateur) et l'encadrant académique (le maître de stage industriel est invité).\n"
                "Déroulement : 25 minutes de présentation orale suivies de 20 minutes de questions-réponses.\n"
                "Barème d'évaluation du PFE : Rigueur technique et qualité des résultats (40%), Qualité du "
                "rapport écrit (25%), Présentation orale et maîtrise des questions (20%), Appréciation de "
                "l'entreprise d'accueil (15%).",
            ),
        ],
    ]
    p3 = data_dir / "administratif" / "guide_stage_pfe.pdf"
    _write_pdf(p3, "Guide Officiel des Stages et du PFE", stage_pages)
    created.append(p3)

    # 4. Catalogue des filières (4 pages)
    filiere_pages = [
        [
            (
                "Présentation du Cycle Ingénieur et Choix de Filière",
                "La formation d'ingénieur à l'ENSTAB s'étend sur 3 ans (6 semestres, 180 crédits ECTS).\n"
                "La 1re année constitue un tronc commun scientifique et technique (mathématiques appliquées, "
                "algorithmique, physique, électronique, bases de données, langues et management).\n"
                "À l'issue de la 1re année, l'étudiant choisit l'une des 3 filières de spécialisation pour "
                "les 2e et 3e années : SETP, GIML ou TIISE. L'affectation tient compte des vœux classés "
                "de l'étudiant et de son classement académique.",
            ),
        ],
        [
            (
                "Filière 1 : Systèmes Énergétiques et Technologies Propres (SETP)",
                "Objectif : former des ingénieurs capables de concevoir, optimiser et piloter des systèmes "
                "énergétiques durables et décarbonés.\n"
                "Modules phares : thermodynamique avancée, solaire photovoltaïque et thermique, énergie "
                "éolienne et hydrogène vert, stockage d'énergie et batteries, efficacité énergétique des "
                "bâtiments, réseaux électriques intelligents (Smart Grids).\n"
                "Public idéal : étudiants attirés par la physique appliquée, le génie énergétique et la "
                "transition écologique.",
            ),
        ],
        [
            (
                "Filière 2 : Génie Industriel et Management Logistique (GIML)",
                "Objectif : former des ingénieurs experts en optimisation des processus industriels, "
                "chaîne logistique (Supply Chain) et pilotage de la performance.\n"
                "Modules phares : recherche opérationnelle et optimisation, Lean Management et Six Sigma, "
                "systèmes ERP (SAP), gestion de production et maintenance prédictive, Supply Chain 4.0, "
                "Data Analytics appliqué à l'industrie.\n"
                "Public idéal : étudiants aimant l'organisation, l'analyse quantitative et le management de projets.",
            ),
        ],
        [
            (
                "Filière 3 : Technologies de l'Information, IA et Systèmes Embarqués (TIISE)",
                "Objectif : former des ingénieurs polyvalents en intelligence artificielle, science des données, "
                "développement logiciel et systèmes embarqués communicants.\n"
                "Modules phares : Machine Learning et Deep Learning, traitement du langage naturel (NLP) et "
                "vision par ordinateur, systèmes embarqués temps réel et IoT, architectures Cloud & Big Data, "
                "ingénierie des bases de données et cybersécurité industrielle.\n"
                "Public idéal : étudiants passionnés par l'informatique, l'IA, les mathématiques des données et l'IoT.",
            ),
        ],
    ]
    p4 = data_dir / "orientation" / "catalogue_filieres_enstab.pdf"
    _write_pdf(p4, "Catalogue des Filières et Spécialités", filiere_pages)
    created.append(p4)

    return created


if __name__ == "__main__":
    paths = generate_all_demo_pdfs()
    for p in paths:
        print(f"PDF généré : {p}")
