# Proposition de recherche — UE16 NLP (Master Management & IA, Dauphine-PSL)

**Groupe : Valentin Proux & Constantin Beraud**

## Titre

**Quand les mots ne suffisent plus : recherche lexicale, dense et hybride pour le RAG sur des rapports énergétiques français**

*Sous-titre : décalage de vocabulaire, transfert interlingue et coût de la réécriture par LLM*

> **État d'avancement (8 décembre).** Toutes les expériences prévues sont faites et reproductibles dans le notebook [`RAG_Energie_FR.ipynb`](RAG_Energie_FR.ipynb). Un premier jet complet de la note LaTeX est dans [`rapport/`](rapport/main.tex). La section 5 résume les premiers résultats ; il reste la relecture et la finalisation (section 7).

---

## 1. Contexte et motivation

Les systèmes de **RAG** (Retrieval-Augmented Generation) sont devenus la façon standard de brancher un LLM sur la documentation d'une organisation : régulation, rapports de marché, notes de conjoncture. La qualité de la réponse finale dépend d'abord de **l'étape de recherche** : si la bonne page n'est pas retrouvée, le LLM ne peut pas répondre.

Deux familles de méthodes s'opposent :

- **La recherche lexicale** (TF-IDF, BM25) compare les mots de la requête à ceux des documents. C'est le prolongement direct du TP 3. Elle est rapide, peu chère et interprétable. En revanche, elle échoue quand la requête et le document **n'emploient pas les mêmes mots** : c'est le *vocabulary mismatch problem* (Furnas et al., 1987).
- **La recherche dense** compare des embeddings de phrases. Elle prolonge la sémantique distributionnelle vue au TP 2 (« *you shall know a word by the company it keeps* »). Elle capture la synonymie et la paraphrase, mais elle est plus coûteuse, moins interprétable et parfois faible sur les **entités, chiffres et termes techniques**.

Dans un domaine technique comme l'énergie (sigles comme TRVE, ARENH, PPE, GNL ; chiffres comme « 8,5 Md€ » ; tableaux), on ne sait pas a priori laquelle l'emporte. Comme vu en cours (slides 27–29), le bon choix est un **compromis performance / coût / souveraineté**. Ce projet vise à **objectiver ce compromis** et surtout à **expliquer quand et pourquoi** chaque approche échoue.

## 2. Questions de recherche et hypothèses

**Question principale.** Sur un corpus technique français, la recherche lexicale reste-t-elle compétitive face aux embeddings denses ? Quelles propriétés linguistiques d'une requête permettent de prédire quelle approche gagnera ?

| # | Sous-question | Hypothèse | Statut (premiers résultats) |
|---|---|---|---|
| **RQ1** | Quelle est la performance comparée des méthodes lexicales, denses, hybrides et avec reranking sur les requêtes en français, et à quel coût ? | H1 : l'hybride domine. Le BM25 bien prétraité reste compétitif face aux petits modèles denses. | ✅ Confirmée |
| **RQ2** | Le **taux de recouvrement lexical** entre la requête et la page pertinente explique-t-il l'écart entre lexical et dense ? | H2 : l'avantage du dense croît quand le recouvrement diminue. C'est notre contribution centrale, mesurée requête par requête. | ✅ Confirmée, avec un croisement des courbes |
| **RQ3** | Les performances varient-elles selon le **type de question**, le **format**, la **modalité** de la page et l'**origine** de la requête ? | H3 : le lexical est fort sur les requêtes « mot-clé » et numériques, faible sur les questions ouvertes et multi-sauts. Les graphiques pénalisent toutes les méthodes. Les requêtes synthétiques favorisent le lexical. | ⚠️ Largement réfutée : seul l'avantage du lexical sur le numérique tient |
| **RQ4** | Que devient chaque méthode quand la **même requête** est posée dans une autre langue (EN, ES, IT, DE, PT) ? | H4 : le lexical s'effondre, sauf en partie avec les n-grammes de caractères pour les langues romanes. Le dense multilingue se dégrade peu. | ✅ Confirmée ; anomalie expliquée par la **hubness** |
| **RQ5** | Une **réécriture de la requête par un LLM** (traduction, HyDE, décomposition) améliore-t-elle la recherche, et à quel coût ? | H5 : gain fort en interlingue et sur les multi-sauts, faible ailleurs ; coût/bénéfice défavorable sur les requêtes simples. | ✅ Confirmée en interlingue et sur le coût ; ❌ réfutée sur les multi-sauts |

## 3. Corpus

**ViDoRe v3 — Energy (FR)** ([`vidore/vidore_v3_energy`](https://hf.co/datasets/vidore/vidore_v3_energy) ; Loison et al., 2026, arXiv:2601.08620), licence **CC-BY-4.0**.

| Élément | Valeur |
|---|---|
| Documents | **41 rapports publics** français sur l'énergie : SDES, CRE, Médiateur de l'énergie, PPE, INRAE, Insee régionales… |
| Pages | **2 225 pages** (878 k mots, médiane 401 mots par page). On utilise leur texte en Markdown, issu de l'OCR. **87 pages quasi vides** (< 20 mots : couvertures, colophons) sont exclues de tous les index ; aucune n'est pertinente pour une requête. |
| Requêtes | **308 requêtes uniques × 6 langues = 1 848 requêtes**. Ce sont des traductions parallèles avec les mêmes jugements, ce qui garantit un contrôle parfait pour RQ4. |
| Jugements de pertinence | **6 618 qrels gradués** (1 = partiellement pertinent, 2 = pertinent) ; **3,6 pages pertinentes par requête** en moyenne. |
| Métadonnées des requêtes | Type de question (7 classes), format (question / instruction / mots-clés), modalité du contenu (texte, tableau, graphique, infographie…), origine (**humaine : 194** ; **synthétique : 114**). |

Ces métadonnées sont rares dans les benchmarks. Elles permettent une **analyse d'erreurs stratifiée** sans annotation supplémentaire.

## 4. Méthodes

### 4.1 Systèmes comparés

| Famille | Systèmes | Rôle |
|---|---|---|
| **Lexical** (baseline du cours) | TF-IDF (cosinus) sur formes, **lemmes** (spaCy `fr_core_news_sm`) et **n-grammes de caractères** (3–5) ; BM25 sur formes et lemmes, implémenté en matrice creuse, k1 et b réglés sur le dev | Baseline, liens avec les TP 2 et 3 |
| **Dense** | `multilingual-e5-base` (278 M), **`bge-m3`** (568 M, multilingue), **`Solon-embeddings-large`** (560 M, spécialisé français) ; pages découpées en passages de 200 mots, score de page = max des passages | Comparer multilingue et spécialisé français |
| **Hybride** | Fusion des rangs (*Reciprocal Rank Fusion*, k = 60) et combinaison convexe des scores normalisés BM25 + dense, poids α réglé sur le dev | Tester si les deux approches se complètent |
| **Reranking** | Cross-encoder **`bge-reranker-v2-m3`** sur les 30 premiers candidats de l'hybride | Architecture standard en production |
| **Réécriture par LLM** (RQ5) | Traduction vers le français, **HyDE** / query2doc et décomposition en sous-requêtes, avec **`Qwen2.5-7B-Instruct`** quantifié en 4 bits, exécuté **en local** via Ollama | Volet « agentique », mesuré face à son coût ; souveraineté (aucune donnée ne sort de la machine) |

### 4.2 Protocole d'évaluation

- **Métriques** : **nDCG@10** (métrique principale, qui exploite les jugements gradués), Recall@{5, 10, 100} et MRR@10.
- **Coût** : temps d'indexation, **latence médiane à chaud, une requête à la fois**, et nombre de tokens pour les conditions LLM. On trace une **frontière de Pareto** entre nDCG@10 et la latence.
- **Rigueur statistique** :
  - séparation **dev (30 %) / test (70 %) par `query_id`**, commune aux 6 langues pour éviter toute fuite. Tous les choix (vue et paramètres de BM25, encodeur retenu, α) sont faits uniquement sur le dev ;
  - **intervalles de confiance à 95 % par bootstrap** et **tests de permutation appariés**, avec correction de Holm ;
  - **robustesse** : toute la sélection est refaite sur **20 séparations dev/test** pour vérifier que les conclusions ne dépendent pas du découpage.
- **Analyse de RQ2** : pour chaque requête, recouvrement lexical (proportion des lemmes pleins de la requête présents dans la page pertinente), relié à l'écart ΔnDCG(dense − BM25) par corrélation de Spearman, par quartiles et par une régression avec erreurs robustes (contrôles : format, origine, longueur).
- **Analyse de la hubness** (RQ4) : asymétrie de la distribution des k-occurrences N10 (Radovanović et al., 2010), par encodeur et par langue.
- **Analyse d'erreurs qualitative** : cas typiques où l'une des familles réussit et l'autre échoue.

## 5. Premiers résultats

Requêtes françaises du test (216 requêtes), nDCG@10 avec IC 95 % :

| Système | nDCG@10 | Latence / requête |
|---|---|---|
| Hybride + reranker | 0,622 [0,577 ; 0,665] | 5,6 s |
| **Hybride BM25 + Solon (α = 0,7)** | **0,610** [0,566 ; 0,652] | **33 ms** |
| Dense Solon / bge-m3 | 0,575 | 32–33 ms |
| **BM25 lemmes** | 0,550 | 0,012 ms |
| Dense e5 | 0,493 | 16 ms |

- **RQ1.**
  - BM25 bien réglé bat le petit encodeur e5 et ne reste qu'à 2,5 points des grands encodeurs, pour un coût d'indexation environ 15 000 fois inférieur.
  - L'hybride bat significativement ses deux composantes : +0,035 sur Solon (p = 0,004) et +0,059 sur BM25 (p < 0,001).
  - Le reranker n'apporte **pas de gain significatif** sur l'hybride (+0,012, p = 0,36) pour une latence **170 fois** plus élevée.
- **RQ2.** L'écart dense − BM25 diminue quand le recouvrement lexical augmente (ρ = −0,19 pour Solon ; coefficient de régression −0,45, p < 0,001). Les courbes **se croisent** :
  - quand la requête et la page partagent peu de mots, le dense gagne (0,38 contre 0,27) ;
  - quand elles en partagent beaucoup, BM25 gagne (0,75 contre 0,68).
- **RQ3.**
  - Les questions multi-sauts et ouvertes sont les plus difficiles pour tous les systèmes. Les pages de graphiques ne sont **pas** pénalisées : leur titre et leur légende OCRisés suffisent.
  - Les requêtes synthétiques sont plus difficiles que les humaines pour **tous** les systèmes, contrairement à H3.
- **RQ4.**
  - BM25 ne garde que 9 à 32 % de sa performance hors du français. Les n-grammes de caractères en gardent environ deux tiers pour les langues romanes. Les grands encodeurs multilingues en gardent 89 à 97 %.
  - La chute de **e5 en portugais** (60 %) s'explique par la **hubness** : quelques pages captent une grande partie des requêtes (asymétrie 15,2 contre environ 2 pour les autres encodeurs).
  - Sur les 24 couples encodeur × langue, hubness et performance sont corrélées à **ρ = −0,93**.
  - Cette chute ne vient **pas** des pages quasi vides, contrairement à ce qu'on avait d'abord supposé : une fois celles-ci filtrées, d'autres pages deviennent des hubs.
- **RQ5.**
  - **Traduire la requête** en français avant l'hybride fait gagner jusqu'à +0,21 (anglais : 0,365 → 0,573), de façon significative dans les 5 langues. On égale ainsi le reranker pour une latence deux fois plus faible.
  - En français, **HyDE et la décomposition n'apportent aucun gain significatif**, pour 280 à 670 fois la latence de l'hybride. La décomposition fait même perdre 3,5 points sur les questions multi-sauts.
- **Analyses complémentaires.**
  - **Corriger la hubness confirme qu'elle cause la chute.** La correction CSLS fait remonter e5 de 8,9 points en portugais (de 60 % à 76 % du français), et le gain est d'autant plus fort que la hubness initiale l'était (ρ = 0,75). Elle n'apporte rien aux encodeurs peu sujets à la hubness.
  - **Régler le poids α de l'hybride pour chaque langue** récupère sans aucun coût de 3 à 14 points. La traduction par LLM ajoute encore 3 à 6 points par-dessus.
  - **Choisir BM25 ou le dense requête par requête ne se prédit pas.** Un oracle laisserait 5,4 points de marge, mais un routeur appris reste au niveau du hasard (AUC 0,47). Fusionner les deux est donc plus sûr que de parier sur l'un d'eux.
- **Robustesse.** Sur 20 séparations dev/test, l'hybride bat significativement le dense et BM25 dans 20 cas sur 20, et l'effet de la RQ2 garde son signe dans 20 cas sur 20. La séparation principale est plutôt défavorable (hybride à 0,610 contre 0,628 en moyenne).

## 6. Limites

- **Corpus restreint** : 41 documents et 2,2 k pages. La tâche est plus facile qu'en production, ce qui gonfle les scores absolus. Les comparaisons relatives restent valides.
- **Perte d'information à l'OCR** : le Markdown appauvrit les graphiques et infographies.
- **Requêtes partiellement synthétiques** et **traductions automatiques** : biais possibles, contrôlés via la variable d'origine.
- **Reranker et réécritures LLM** évalués sur une seule séparation (trop coûteux à recalculer sur 20). Un seul LLM testé.
- **Latences** mesurées sur un seul ordinateur portable ; elles dépendent de l'alimentation et de la température. Les ordres de grandeur, et donc les conclusions, n'en dépendent pas.
- **Biais de domaine et de date** : documents publics français de 2016 à 2025 ; la généralisation à d'autres domaines n'est pas garantie.

## 7. Planning

| Période | Étapes |
|---|---|
| 24 nov. – 1er déc. | Exploration du corpus, baselines lexicales, encodeurs denses, hybride, reranker, RQ2 à RQ4 et hubness. **Fait.** Déclaration du sujet le **1er décembre**. |
| 1er – 8 déc. | RQ5 (réécriture par LLM local), robustesse sur 20 séparations, premier jet de la note LaTeX. **Fait.** **Proposition détaillée le 8 décembre.** |
| 8 – 13 déc. | Intégration des retours de l'enseignant ; exécution finale du notebook sur secteur, pour des latences homogènes. |
| 13 – 18 déc. | Relecture et finalisation de la note (≥ 5 pages) et du notebook. **Rendu final le 18 décembre.** |

## Références

- Loison, A., Macé, Q., Edy, A., Xing, V., Balough, T., Moreira, G., Liu, B., Faysse, M., Hudelot, C. & Viaud, G. (2026). *ViDoRe V3: A Comprehensive Evaluation of Retrieval Augmented Generation in Complex Real-World Scenarios*. arXiv:2601.08620.
- Robertson, S. & Zaragoza, H. (2009). *The Probabilistic Relevance Framework: BM25 and Beyond*. Foundations and Trends in IR.
- Furnas, G. et al. (1987). *The vocabulary problem in human-system communication*. CACM.
- Karpukhin, V. et al. (2020). *Dense Passage Retrieval for Open-Domain Question Answering*. EMNLP.
- Thakur, N. et al. (2021). *BEIR: A Heterogeneous Benchmark for Zero-shot Evaluation of Information Retrieval Models*. NeurIPS.
- Wang, L. et al. (2024). *Multilingual E5 Text Embeddings: A Technical Report*. arXiv:2402.05672.
- Chen, J. et al. (2024). *BGE M3-Embedding*. arXiv:2402.03216.
- Cormack, G. et al. (2009). *Reciprocal Rank Fusion outperforms Condorcet and individual rank learning methods*. SIGIR.
- Nogueira, R. & Cho, K. (2019). *Passage Re-ranking with BERT*. arXiv:1901.04085.
- Radovanović, M. et al. (2010). *Hubs in Space: Popular Nearest Neighbors in High-Dimensional Data*. JMLR.
- Dinu, G. et al. (2015). *Improving Zero-Shot Learning by Mitigating the Hubness Problem*. ICLR Workshop.
- Gao, L. et al. (2023). *Precise Zero-Shot Dense Retrieval without Relevance Labels (HyDE)*. ACL.
- Wang, L. et al. (2023). *Query2doc: Query Expansion with Large Language Models*. EMNLP.
- Press, O. et al. (2023). *Measuring and Narrowing the Compositionality Gap in Language Models*. Findings of EMNLP.
