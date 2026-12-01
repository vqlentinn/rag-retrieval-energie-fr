# Quand les mots ne suffisent plus

**Recherche lexicale, dense et hybride pour le RAG sur des rapports énergétiques français : décalage de vocabulaire, transfert interlingue et coût de la réécriture par LLM**

Valentin Proux & Constantin Beraud. Projet de recherche de l'UE16 *Traitement Automatique du Langage*, Master Management & IA, Université Paris Dauphine-PSL (2026).

📄 [Article (PDF)](rapport/main.pdf) · 📓 [Notebook](RAG_Energie_FR.ipynb) · 📝 [Proposition de recherche](PROPOSITION.md)

---

**État :** projet terminé (UE16 TAL, 2026) : note de recherche et notebook reproductible.

## Résumé

La qualité d'un système de RAG dépend d'abord de son étape de recherche. Nous comparons une quinzaine de systèmes de recherche, lexicaux (TF-IDF, BM25), denses (e5, BGE-M3, Solon), hybrides, avec reranker ou avec réécriture de la requête par un LLM local, sur [ViDoRe v3 Energy](https://hf.co/datasets/vidore/vidore_v3_energy) : 2 225 pages de rapports publics et 308 requêtes posées en 6 langues. Le protocole est rigoureux : séparation dev/test sans fuite entre langues, intervalles bootstrap, tests appariés corrigés, robustesse sur 20 séparations.

| Système (requêtes FR, test) | nDCG@10 | Latence / requête |
|---|---|---|
| Hybride + reranker | 0,622 | 5,6 s |
| **Hybride BM25 + Solon** | **0,610** | **33 ms** |
| Dense (Solon / BGE-M3) | 0,575 | 33 ms |
| BM25 (lemmes) | 0,550 | 0,01 ms |

**Principaux résultats**

- **L'hybride est le meilleur compromis.** Il bat significativement ses deux composantes. Le reranker n'apporte pas de gain significatif sur lui, pour une latence 170 fois plus élevée.
- **Le décalage de vocabulaire explique quand le dense gagne.** Quand la requête et la page partagent peu de mots, le dense gagne ; quand elles en partagent beaucoup, BM25 reprend l'avantage, et les courbes se croisent. Ce choix ne se prédit pas avant la recherche (AUC du routeur : 0,47), d'où l'intérêt de fusionner les deux.
- **La hubness explique l'effondrement interlingue d'un encodeur.** Elle est très corrélée à la perte de performance (ρ = −0,93), et sa correction (CSLS) fait regagner jusqu'à 9 points.
- **En interlingue, régler le poids de fusion par langue récupère jusqu'à 14 points sans coût.** Traduire la requête avec un LLM local en ajoute 3 à 6, et égale le reranker pour une latence deux fois plus faible. En français, HyDE et la décomposition n'apportent rien de significatif.

## Contenu du dépôt

| Chemin | Contenu |
|---|---|
| [`RAG_Energie_FR.ipynb`](RAG_Energie_FR.ipynb) | Notebook autonome et exécuté : données, prétraitement spaCy, tous les systèmes, évaluation, RQ1 à RQ5, hubness, robustesse, analyses complémentaires |
| [`rapport/`](rapport/) | Note de recherche LaTeX (`main.tex`, `refs.bib`) et PDF compilé |
| [`PROPOSITION.md`](PROPOSITION.md) | Proposition de recherche (questions, hypothèses, protocole, premiers résultats) |
| `figures/` | Figures du rapport, générées par le notebook |
| `cache/` | Résultats intermédiaires : tokens spaCy, plongements, scores du reranker, réécritures du LLM (`llm__*.json`) |
| `data/` | Texte du corpus, requêtes et jugements de pertinence (extraits de ViDoRe v3 Energy) |
| `run_notebook.sh` | Ré-exécution complète du notebook en ligne de commande |

## Reproduire les résultats

Avec Python 3.12 :

```bash
python -m venv .venv && source .venv/bin/activate
```

```bash
pip install -r requirements.txt
```

```bash
python -m spacy download fr_core_news_sm
```

```bash
./run_notebook.sh
```

Avec le dossier `cache/` fourni, l'exécution complète prend environ 20 minutes : les plongements, les scores du reranker et les réécritures du LLM sont relus depuis le cache. Les trois encodeurs sont tout de même téléchargés (environ 5 Go), car ils servent à mesurer les latences. Sans le cache, il faut compter environ 1 h de calcul des plongements sur GPU, et un serveur [Ollama](https://ollama.com) avec le modèle `qwen2.5:7b` pour la RQ5.

**Google Colab** : ouvrir le notebook avec les dossiers `cache/` et `data/` à côté, puis *Exécution → Tout exécuter* ; les dépendances s'installent dans la première cellule.

Les latences du rapport ont été mesurées sur un MacBook Air (GPU Apple, MPS), sur secteur. Sur batterie, elles sont environ trois fois plus élevées.

Pour compiler l'article (pdflatex + bibtex, ou `tectonic main.tex`) :

```bash
cd rapport && pdflatex main && bibtex main && pdflatex main && pdflatex main
```

## Données et licence

Corpus : **ViDoRe v3 Energy**, sous licence [CC-BY-4.0](https://creativecommons.org/licenses/by/4.0/). Référence : Loison et al. (2026), *ViDoRe V3: A Comprehensive Evaluation of Retrieval Augmented Generation in Complex Real-World Scenarios*, arXiv:2601.08620. Les fichiers de `data/` en sont extraits ; seul le texte des pages est utilisé.
