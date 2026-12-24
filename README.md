<div align="center">

<img src="assets/banner.svg" alt="ClearEtNet : les mêmes six valeurs vues brutes, puis avec Min-Max, puis avec Robust Scaler" width="100%">

# 🧪 Data Preprocessing Lab

**Une suite pédagogique interactive pour préparer ses données en Machine Learning.**<br>
Data Cleaning · Outliers · Standardisation · Normalisation, en HTML/CSS/JS et sans backend.

[![Licence MIT](https://img.shields.io/badge/Licence-MIT-aaff00?style=flat-square&labelColor=12121a)](LICENSE)
[![JavaScript](https://img.shields.io/badge/JavaScript-vanilla-F7DF1E?style=flat-square&logo=javascript&logoColor=F7DF1E&labelColor=12121a)](#-aperçu-technique)
[![Chart.js 4.4.1](https://img.shields.io/badge/Chart.js-4.4.1-ff3c78?style=flat-square&logo=chartdotjs&logoColor=ff3c78&labelColor=12121a)](https://www.chartjs.org/)
[![Backend : aucun](https://img.shields.io/badge/Backend-aucun-007f96?style=flat-square&labelColor=12121a)](#-installation-et-utilisation)
[![Dernier commit](https://img.shields.io/github/last-commit/amine-LabsCraft/ClearEtNet?style=flat-square&label=Dernier%20commit&color=bf80ff&labelColor=12121a)](https://github.com/amine-LabsCraft/ClearEtNet/commits/main)

[**▶ Essayer Data Cleaning**](https://htmlpreview.github.io/?https://github.com/amine-LabsCraft/ClearEtNet/blob/main/StanNormNett/Data%20cleaning/cleaning2.html) &nbsp;·&nbsp;
[**🗺️ Voir la carte mentale**](https://htmlpreview.github.io/?https://github.com/amine-LabsCraft/ClearEtNet/blob/main/StanNormNett/schema.html) &nbsp;·&nbsp;
[**🚀 Installer**](#-installation-et-utilisation) &nbsp;·&nbsp;
[**🧭 Choisir une méthode**](#-quelle-méthode-choisir-)

</div>

---

## 🎯 Aperçu du projet

Chaque outil est un fichier HTML autonome : on l'ouvre dans un navigateur, on charge des données, et on voit l'effet de la transformation avant/après, avec statistiques et explications.

L'animation du haut utilise de vraies valeurs, calculées par l'outil Normalisation :

| | | | | | | |
|---|---:|---:|---:|---:|---:|---:|
| **X brut** | 2 | 4 | 6 | 8 | 10 | **100** |
| **Min-Max** | 0 | 0,02 | 0,04 | 0,06 | 0,08 | **1** |
| **Robust Scaler** | −1 | −0,6 | −0,2 | 0,2 | 0,6 | **18,6** |

Une seule valeur aberrante suffit pour que Min-Max écrase tout le reste. Sur ces données, le diagnostic automatique donne **80/100 à Robust Scaler** et 60/100 à Min-Max.

<details>
<summary><b>📋 Table des matières</b></summary>

- [Les 4 outils](#-les-4-outils)
- [Quelle méthode choisir ?](#-quelle-méthode-choisir-)
- [Cas d'usage](#-cas-dusage)
- [Les 9 méthodes de mise à l'échelle](#-les-9-méthodes-de-mise-à-léchelle)
- [Import, résultats et export](#-import-résultats-et-export)
- [Installation et utilisation](#-installation-et-utilisation)
- [Structure du projet](#-structure-du-projet)
- [Aperçu technique](#-aperçu-technique)
- [Limites connues](#-limites-connues)
- [Contribuer](#-contribuer)
- [Auteur et licence](#-dernière-ligne-du-dataset)

</details>

---

## 🧰 Les 4 outils

| Outil | Ce qu'on y fait | Ouvrir |
|---|---|---|
| 🧹 **Data Cleaning** v2.0 | Corriger 11 catégories de problèmes sur des datasets intégrés | [en ligne](https://htmlpreview.github.io/?https://github.com/amine-LabsCraft/ClearEtNet/blob/main/StanNormNett/Data%20cleaning/cleaning2.html) · [fichier](StanNormNett/Data%20cleaning/cleaning2.html) |
| 🎯 **Outliers** v2 | Détecter les valeurs aberrantes, puis comparer 3 traitements | [fichier](StanNormNett/Outliers/outliers2.html) |
| ⚖️ **Standardisation** v3.0 | Centrer et réduire avec 4 méthodes, avec diagnostic automatique | [fichier](StanNormNett/StandaNorma/TechniqueStanda/web_stand3.html) |
| 📏 **Normalisation** v4.0 | Ramener à une même échelle avec 6 méthodes, avec diagnostic automatique | [fichier](StanNormNett/StandaNorma/TechniqueNorma/web_norm.html) |

Les trois outils marqués « fichier » dessinent leurs graphiques avec Chart.js : [ouvrez-les en local](#-installation-et-utilisation) pour les voir complets.

<details>
<summary><b>🧹 Data Cleaning : les 11 catégories et les datasets</b></summary>

<br>

L'affichage avant/après colore les cellules selon la correction appliquée.

| # | Catégorie | Méthodes disponibles |
|---|-----------|----------------------|
| 01 | **Valeurs manquantes** | Suppression, moyenne, médiane, mode, constante |
| 02 | **Doublons** | Détection et suppression (clé null-safe, déduplication canonique) |
| 03 | **Outliers** | Suppression IQR, capping (winsorisation), remplacement par la médiane |
| 04 | **Erreurs de type** | Conversion `string → number` automatique |
| 05 | **Texte inconsistant** | Minuscules, majuscules, capitalisation |
| 06 | **Espaces parasites** | Trim sur toutes les colonnes textuelles |
| 07 | **Log transform** | `log(1 + X)` pour distributions étalées à droite |
| 08 | **Standardisation** | Z-Score pour variables multi-échelles |
| 09 | **Données temporelles** | Parsing multi-formats ISO, extraction (année/mois/jour), calcul d'écarts, forward/backward fill |
| 10 | **Encodage catégoriel** | One-Hot Encoding, Label Encoding, encodage par fréquence relative |
| 11 | **Cohérence sémantique** | Âges hors bornes [0-120], salaires négatifs, dates d'embauche antérieures à la naissance |

| Dataset | Catégorie | Description |
|---------|-----------|-------------|
| `students_missing` | Valeurs manquantes | 12 étudiants, colonnes âge/note/salaire_stage avec nulls |
| `medical_missing` | Valeurs manquantes | 10 patients, colonnes tension/poids/glycémie |
| `sales_dup` | Doublons | 12 ventes avec lignes identiques répétées |
| `salary_outlier` | Outliers | Salaires avec valeurs aberrantes (520k€, -8k€) |
| `products_type` | Erreurs de type | Prix/stock stockés en string |
| `employees_text` | Texte inconsistant | Noms/genres/pays en casse mixte |
| `clients_spaces` | Espaces | Noms/emails avec espaces parasites |
| `revenue_log` | Log transform | Revenus d'entreprises (8 500 → 95 000 000) |
| `sensors_scale` | Standardisation | 4 capteurs : temp_C, pression_Pa, humidité, CO₂ |
| `dates_mixed` | Dates | 4 formats différents dans la même colonne |
| `categories_encoding` | Encodage | Produits avec catégorie/marque/région |
| `semantic_errors` | Cohérence | Âges négatifs, salaires < 0, dates incohérentes |

</details>

<details>
<summary><b>🎯 Outliers : détection et traitements</b></summary>

<br>

| Étape | Choix proposés |
|---|---|
| **Données** | 3 démos (salaires, capteurs industriels, données médicales), saisie manuelle ou import CSV |
| **Détection** | IQR × 1,5 ou Z-Score avec seuil à 3 |
| **Traitement** | Suppression, capping (winsorisation) ou transformation log |
| **Résultat** | Application étape par étape, comparaison des 3 traitements, export CSV |

</details>

<details>
<summary><b>⚖️ Standardisation : les 4 méthodes</b></summary>

<br>

Centre les données numériques, et les réduit selon la méthode choisie.

| # | Méthode | Formule | Usage recommandé |
|---|---------|---------|-----------------|
| 01 | **Z-Score** | `(X - μ) / σ` | ML classique, SVM, PCA, données symétriques |
| 02 | **Robust Scaler** | `(X - médiane) / IQR` | Données avec outliers, finance, capteurs |
| 03 | **Mean Normalization** | `(X - μ) / (max - min)` | Recherche académique, comparaisons |
| 04 | **Unit Vector** | `X / ‖X‖` (L1 ou L2) | NLP, similarité cosinus, embeddings |

</details>

<details>
<summary><b>📏 Normalisation : les 6 méthodes et les nouveautés v4.0</b></summary>

<br>

| # | Méthode | Formule | Plage résultat |
|---|---------|---------|----------------|
| 01 | **Min-Max** | `(X - min) / (max - min)` | `[0, 1]` ou `[-1, 1]` |
| 02 | **MaxAbs** | `X / max\|X\|` | `[-1, 1]`, préserve le signe |
| 03 | **Robust Scaler** | `(X - médiane) / IQR` | Non borné |
| 04 | **Quantile uniforme** | rang percentile (Hyndman-Fan 7) | `[0, 1]` |
| 05 | **Quantile normal** | `Φ⁻¹(F(X))` (approx. Beasley-Springer-Moro) | Gaussien |
| 06 | **Decimal Scaling** | `X / 10^k` avec `k = ceil(log10(max\|X\|))` | `[-1, 1]` |

- Quantiles calculés par **interpolation linéaire** (Hyndman-Fan type 7), plus précis que l'indexage direct, avec gestion des égalités par rang moyen
- **Sélection de colonne par onglet** : chaque onglet (liste, CSV, coller) garde son propre état `selCol`
- **IQR = 0** dans Robust Scaler : `σ` sert de diviseur de secours, avec un avertissement visible
- **7 variantes** dans la comparaison, dont Min-Max [-1, 1] et Quantile normal
- Export CSV via `Blob + URL.createObjectURL`, compatible Firefox

</details>

---

## 🧭 Quelle méthode choisir ?

Ce schéma résume les règles de score du diagnostic de l'outil Normalisation :

```mermaid
flowchart TD
    A(["Vos données"]) --> B{{"Outliers ?<br/>IQR × 1,5"}}
    B -- "non" --> C{{"Valeurs négatives,<br/>centrées sur 0 ?"}}
    B -- "au moins 2, ou 1 seul<br/>avec asymétrie > 1" --> R["Robust Scaler"]
    C -- "non" --> D{{"Asymétrie > 2 ?"}}
    C -- "oui" --> M["MaxAbs"]
    D -- "non" --> N["Min-Max"]
    D -- "oui" --> Q["Quantile"]

    classDef depart fill:#12121a,stroke:#e8e8f5,color:#e8e8f5
    classDef question fill:#12121a,stroke:#00e5ff,color:#e8e8f5
    classDef methode fill:#aaff00,stroke:#5c8a00,color:#0a0a0f
    class A depart
    class B,C,D question
    class R,M,Q,N methode
```

Dans l'application, le diagnostic va plus loin :

1. Il calcule skewness, kurtosis (excès), nombre d'outliers, présence de négatifs et magnitude maximale
2. Il attribue un **score sur 100** à chaque méthode
3. Il affiche un **arbre de décision** pas à pas
4. Il explique **pourquoi les autres méthodes conviennent moins**
5. Il propose d'**appliquer directement** la méthode recommandée

<details>
<summary><b>Exemple avec le preset « Avec outlier » (10, 20, … 90, 1000)</b></summary>

```
[?] Y a-t-il des outliers ? (IQR × 1.5)
    → OUI : 1 valeur hors bornes, [1000]

[!] Min-Max et MaxAbs seront distordus
    L'outlier devient le max et compresse les valeurs normales.
    On passe aux méthodes robustes.

[?] Distribution très asymétrique ? skewness = 2.63
    → OUI

[✓] ROBUST SCALER recommandé (score : 80/100)
    Médiane = 55, IQR = 45 : insensibles aux extrêmes.
```

</details>

---

## 📊 Cas d'usage

- 🎓 **Étudiants en data science** : comprendre visuellement l'effet de chaque transformation
- 👨‍🏫 **Enseignants** : illustrer les méthodes en cours avec des exemples interactifs
- 🔍 **Explorateurs de données** : tester vite quelle méthode convient à un nouveau dataset
- 📝 **Présentations** : montrer en direct la différence entre Z-Score et Robust Scaler

---

## 📐 Les 9 méthodes de mise à l'échelle

| Méthode | Formule | Outil(s) | Score ML typique |
|---------|---------|----------|-----------------|
| Z-Score | `(x−μ)/σ` | Standardisation | ⭐⭐⭐⭐⭐ |
| Robust Scaler | `(x−med)/IQR` | Standardisation + Normalisation | ⭐⭐⭐⭐⭐ |
| Min-Max | `(x−min)/(max−min)` | Normalisation | ⭐⭐⭐⭐⭐ |
| MaxAbs | `x/max\|x\|` | Normalisation | ⭐⭐⭐⭐ |
| Quantile uniforme | rang percentile | Normalisation | ⭐⭐⭐⭐ |
| Quantile normal | `Φ⁻¹(F(x))` | Normalisation | ⭐⭐⭐⭐ |
| Mean Normalization | `(x−μ)/(max−min)` | Standardisation | ⭐⭐⭐ |
| Unit Vector | `x/‖x‖` (L1/L2) | Standardisation | ⭐⭐⭐ |
| Decimal Scaling | `x/10^k` | Normalisation | ⭐⭐ |

---

## 📥 Import, résultats et export

Standardisation et Normalisation acceptent quatre modes d'entrée :

| Liste simple | Colonnes manuelles | Import CSV | Coller un tableau |
|---|---|---|---|
| `10, 20, 30…` | plusieurs colonnes, noms libres | glisser-déposer `.csv` ou `.txt` | <kbd>Ctrl</kbd> + <kbd>V</kbd> depuis Excel, Google Sheets ou LibreOffice |
| presets prêts à l'emploi | | séparateur `,` `;` ou tabulation détecté | tabulations détectées |

Et affichent les mêmes résultats :

- **Statistiques** avant/après : n, μ, σ, médiane, min, max, IQR, Q1/Q3, outliers
- **Histogrammes** avant/après avec Chart.js (bins adaptatifs √n, entre 4 et 12)
- **Vérification automatique** des propriétés : μ = 0 ? σ = 1 ? ‖X‖ = 1 ? min = 0 ?
- **Comparaison** de toutes les méthodes en même temps
- **Export CSV** du résultat (avec BOM UTF-8 dans Standardisation, pour Excel sous Windows)

---

## 🚀 Installation et utilisation

```bash
git clone https://github.com/amine-LabsCraft/ClearEtNet.git
cd ClearEtNet
```

Ensuite, **double-cliquez** sur le fichier `.html` de votre choix. C'est tout.

| Étape | Action |
|:---:|---|
| **1** | Ouvrir l'outil dans le navigateur |
| **2** | Charger un preset ou ses propres valeurs |
| **3** | Cliquer sur « Diagnostic automatique » |
| **4** | Appliquer la méthode recommandée |
| **5** | Explorer statistiques, histogrammes et comparaison |
| **6** | Exporter le CSV transformé |

<details>
<summary><b>🌐 Passer par un serveur local (optionnel)</b></summary>

```bash
# Python 3
python3 -m http.server 8080

# ou Node.js
npx serve .
```

Avec Python, la carte mentale est alors sur `http://localhost:8080/StanNormNett/schema.html`.

</details>

<details>
<summary><b>🐍 Utiliser les versions Python en ligne de commande</b></summary>

Deux programmes à menu interactif comparent, pour chaque méthode, le calcul manuel, pandas et scikit-learn.

```bash
pip install numpy pandas scikit-learn scipy matplotlib seaborn

python StanNormNett/StandaNorma/TechniqueStanda/main_stan.py
python StanNormNett/StandaNorma/TechniqueNorma/main_norm.py
```

</details>

---

## 📁 Structure du projet

```
ClearEtNet/
├── README.md
├── LICENSE
├── assets/                                    # Animations du README
└── StanNormNett/
    ├── schema.html                            # Carte mentale du prétraitement
    ├── Data cleaning/
    │   ├── cleaning2.html                     # Outil Data Cleaning
    │   ├── La_Bible_Nettoyage_Donnees_Python.pdf
    │   └── Data_Cleaning_Bible_Python.pdf
    ├── Outliers/
    │   ├── outliers2.html                     # Outil Outliers
    │   └── outlier_handled_poids.csv          # Exemple d'export
    └── StandaNorma/
        ├── TechniqueStanda/
        │   ├── web_stand3.html                # Outil Standardisation
        │   ├── main_stan.py                   # Version Python
        │   ├── guide_standardisation.pdf
        │   └── test_diagnostic.csv            # Données de test
        └── TechniqueNorma/
            ├── web_norm.html                  # Outil Normalisation
            ├── main_norm.py                   # Version Python
            └── guide_normalisation.pdf
```

Pas de `npm install`, pas de serveur. Seules ressources externes : Chart.js (`cdnjs.cloudflare.com`) et Google Fonts.

---

## 🔬 Aperçu technique

<details>
<summary><b>Algorithmes implémentés</b></summary>

#### Calcul des quantiles (Normalisation v4)
Méthode **Hyndman-Fan type 7** (standard R et NumPy) :
```
h = (n - 1) × p
Q(p) = sorted[floor(h)] + (h - floor(h)) × (sorted[floor(h)+1] - sorted[floor(h)])
```

#### Inverse CDF normale (Quantile normal)
Approximation **Beasley-Springer-Moro**, erreur < 1.5×10⁻⁸ sur [0, 1] :
```
Φ⁻¹(p) : approximation polynomiale rationnelle (9 coefficients)
Domaine de précision : [2.425×10⁻², 1 - 2.425×10⁻²]
Queues : approximation par série de Taylor
```

#### Détection des outliers
Méthode de **Tukey (IQR × 1.5)** :
```
Q1 = quantile(0.25)
Q3 = quantile(0.75)
IQR = Q3 - Q1
Borne basse = Q1 - 1.5 × IQR
Borne haute = Q3 + 1.5 × IQR
```

#### Skewness et kurtosis
Moments centrés d'ordre 3 et 4 :
```
Skewness = (1/n) × Σ((xᵢ - μ) / σ)³
Kurtosis (excès) = (1/n) × Σ((xᵢ - μ) / σ)⁴ - 3
```

</details>

<details>
<summary><b>Architecture frontend</b></summary>

```
État global
├── tabData = { list, manual, csv, paste }
│   └── chaque onglet : { cols: [{name, vals}], selCol: 0 }
│       → isolation complète entre onglets, pas de variable partagée
│
├── SM (selected method), SA (approche), SR (range), SD (distribution)
│
└── _exportArr / _exportTrans
    → mis à jour uniquement par compute(), jamais par compareAll()
    → garantit que l'export correspond au dernier calcul affiché
```

</details>

<details>
<summary><b>Sécurité XSS</b></summary>

Tous les noms de colonnes fournis par l'utilisateur (CSV, saisie manuelle) sont échappés avant insertion dans `innerHTML` :

```javascript
function escHtml(str) {
  return String(str)
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;')
    .replace(/"/g, '&quot;')
    .replace(/'/g, '&#39;');
}
```

</details>

<details>
<summary><b>Compatibilité navigateurs</b></summary>

| Chrome | Firefox | Edge | Safari | Opera |
|:---:|:---:|:---:|:---:|:---:|
| 90+ ✅ | 88+ ✅ | 90+ ✅ | 14+ ✅ | 76+ ✅ |

> **Note Firefox** : l'export CSV utilise `Blob + URL.createObjectURL` avec `appendChild/removeChild` autour du `click()`. La méthode standard `a.click()` sur un élément non attaché au DOM est ignorée par Firefox.

</details>

---

## 🐛 Limites connues

- Les **accents** dans les noms de colonnes CSV peuvent s'afficher incorrectement si le fichier n'est pas encodé en UTF-8. Solution : l'enregistrer depuis Excel avec Fichier → Enregistrer sous → CSV UTF-8.
- Le **diagnostic automatique** analyse uniquement la **colonne sélectionnée** en cas de données multi-colonnes.
- **Quantile normal** peut produire des valeurs extrêmes (±4σ) pour les outliers prononcés. C'est le comportement attendu.
- Les **symboles mathématiques** (Φ, ‖, μ, σ) peuvent ne pas s'afficher dans certains terminaux.

---

## 🤝 Contribuer

Les contributions sont les bienvenues.

```bash
# 1. Forker le dépôt, puis créer une branche
git checkout -b feature/ma-nouvelle-methode

# 2. Committer vos changements
git commit -m "feat: ajout methode PowerTransformer (Box-Cox)"

# 3. Pousser la branche, puis ouvrir une Pull Request
git push origin feature/ma-nouvelle-methode
```

**Idées à prendre :**

- [ ] **PowerTransformer** (Box-Cox / Yeo-Johnson) dans Normalisation
- [ ] **L-moments** comme alternative robuste aux moments classiques
- [ ] **Comparaison multi-datasets** : appliquer la même méthode à plusieurs CSV
- [ ] **Export JSON** en plus du CSV
- [ ] **Internationalisation** (EN/FR toggle)
- [ ] **Tests unitaires** pour les algorithmes statistiques (Jest / Vitest)
- [ ] **Thème clair** en plus du thème sombre

<details>
<summary><b>Standards de code</b></summary>

- **Pas de framework** : JS vanilla compatible ES5 (pas de `const`/`let` dans les boucles critiques)
- **Pas de `#` dans les couleurs hex** (héritage de la contrainte pptxgenjs, maintenu par cohérence)
- **Échappement systématique** de toutes les données utilisateur avant `innerHTML`
- **`type="button"`** sur tous les `<button>` hors formulaire natif

</details>

---

<div align="center">

## 🧾 Dernière ligne du dataset

Un projet de nettoyage de données se devait de finir sur une ligne propre.

<a href="https://github.com/amine-LabsCraft"><img src="assets/signature.svg" alt="Auteur : Amine Ait Ali. GitHub : amine-LabsCraft. Portfolio : amine-aitali-5752.netlify.app. Licence : MIT." width="100%"></a>

**Auteur**<br>
Amine Ait Ali : [GitHub](https://github.com/amine-LabsCraft), [portfolio](https://amine-aitali-5752.netlify.app/)

Projet sous [licence MIT](LICENSE).

[⬆ Retour en haut](#-data-preprocessing-lab)

</div>
