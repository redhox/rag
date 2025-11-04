# RAG: construction d'un rag & mise en place 

## 1. Définition

Un **RAG (Retrieval-Augmented Generation)** combine :

* **Un modèle de langage (LLM)** → qui génère du texte (GPT, LLaMA, Mistral, etc.)
* **Un moteur de recherche sémantique / base de connaissances** → qui retrouve des informations pertinentes avant la génération.

Le but : permettre au LLM de **répondre avec des faits précis** sans avoir à tout mémoriser dans ses poids.

---

## 2. Les étapes de creation du RAG (pipeline)
```mermaid
flowchart TD
    A[Sources de données PDF, sites, docs, etc.] --> B[Nettoyage &\nformatage]
    B --> C[Découpage en chunks]
    C --> D[Génération d’embeddings]
    D --> E[Stockage en base vectorielle]

``` 

### **Bloc 1 — Collecte et préparation des données**



---

1. **Sources** : documents, bases internes, sites web, PDF, emails, etc.

<details>
    <summary><a>Cliquer pour voir la liste des outils de collecte / ingestion des sources</a></summary>
    
#### 1. **Collecte / ingestion des sources**

But : récupérer automatiquement des fichiers, pages web, mails, bases de données, etc.


| Type de source                      | Outils / libs                                                                                                                                                                                                           | Description                                                                                 |
| ----------------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------- |
| **Fichiers (PDF, DOCX, TXT, etc.)** | [`Unstructured`](https://github.com/Unstructured-IO/unstructured)                                                                                                                                                       | Extraction de texte multi-formats (PDF, DOCX, PPTX, HTML, etc.). Très utilisé dans les RAG. |
|                                     | [`Textract`](https://github.com/deanmalmgren/textract)                                                                                                                                                                  | Extraction simple de texte depuis de nombreux formats.                                      |
|                                     | [`PyMuPDF` (fitz)](https://pymupdf.readthedocs.io/)                                                                                                                                                                     | Lecture fine et rapide des PDF.                                                             |
| **Web (sites, blogs, intranet)**    | [`BeautifulSoup`](https://www.crummy.com/software/BeautifulSoup/), [`lxml`](https://lxml.de/), [`Scrapy`](https://scrapy.org/), [`Playwright`](https://playwright.dev/python/), [`Selenium`](https://www.selenium.dev/) | Extraction et scraping web (HTML, DOM dynamique, etc.).                                     |
| **API / Données structurées**       | `requests`, `httpx`, `aiohttp`                                                                                                                                                                                          | Appels API et ingestion JSON / REST.                                                        |
| **Emails**                          | [`imaplib`](https://docs.python.org/3/library/imaplib.html), [`mailparser`](https://github.com/SpamScope/mail-parser)                                                                                                   | Lecture d’e-mails IMAP/SMTP et parsing du contenu.                                          |
| **Bases de données internes**       | `SQLAlchemy`, `psycopg2`, `pymongo`, `mysql-connector-python`                                                                                                                                                           | Connexion et extraction de données depuis DB SQL/NoSQL.                                     |
| **Cloud / Drive**                   | [`Google Drive API`](https://developers.google.com/drive), [`AWS S3`](https://boto3.amazonaws.com/), [`Azure Blob`](https://learn.microsoft.com/azure/storage/)                                                         | Ingestion depuis le cloud.                        
</details>

---

2. **Nettoyage** : suppression du bruit (HTML, caractères inutiles).
<details>
    <summary><a>Cliquer pour voir la liste des outils de nettoyage / pré-traitement</a></summary>
    
#### 1. **Collecte / ingestion des sources**

But : récupérer automatiquement des fichiers, pages web, mails, bases de données, etc.


| Type de source                      | Outils / libs                                                                                                                                                                                                           | Description                                                                                 |
| ----------------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------- |
| **Fichiers (PDF, DOCX, TXT, etc.)** | [`Unstructured`](https://github.com/Unstructured-IO/unstructured)                                                                                                                                                       | Extraction de texte multi-formats (PDF, DOCX, PPTX, HTML, etc.). Très utilisé dans les RAG. |
|                                     | [`Textract`](https://github.com/deanmalmgren/textract)                                                                                                                                                                  | Extraction simple de texte depuis de nombreux formats.                                      |
|                                     | [`PyMuPDF` (fitz)](https://pymupdf.readthedocs.io/)                                                                                                                                                                     | Lecture fine et rapide des PDF.                                                             |
| **Web (sites, blogs, intranet)**    | [`BeautifulSoup`](https://www.crummy.com/software/BeautifulSoup/), [`lxml`](https://lxml.de/), [`Scrapy`](https://scrapy.org/), [`Playwright`](https://playwright.dev/python/), [`Selenium`](https://www.selenium.dev/) | Extraction et scraping web (HTML, DOM dynamique, etc.).                                     |
| **API / Données structurées**       | `requests`, `httpx`, `aiohttp`                                                                                                                                                                                          | Appels API et ingestion JSON / REST.                                                        |
| **Emails**                          | [`imaplib`](https://docs.python.org/3/library/imaplib.html), [`mailparser`](https://github.com/SpamScope/mail-parser)                                                                                                   | Lecture d’e-mails IMAP/SMTP et parsing du contenu.                                          |
| **Bases de données internes**       | `SQLAlchemy`, `psycopg2`, `pymongo`, `mysql-connector-python`                                                                                                                                                           | Connexion et extraction de données depuis DB SQL/NoSQL.                                     |
| **Cloud / Drive**                   | [`Google Drive API`](https://developers.google.com/drive), [`AWS S3`](https://boto3.amazonaws.com/), [`Azure Blob`](https://learn.microsoft.com/azure/storage/)                                                         | Ingestion depuis le cloud.                        
</details>

---

3. **Structuration** : convertir en `texte brut` ou `JSON`.

<details>
    <summary><a>Cliquer pour voir la liste des outils de Structuration et mise en forme</a></summary>
    Objectif : transformer le texte brut en format standardisé (JSON, parquet, etc.).
    pandas → traitement tabulaire.
    json / orjson / ujson → manipulation de structures JSON.

    PyYAML → stockage des métadonnées.

    spaCy, nltk, textacy → tokenisation, segmentation en phrases, nettoyage linguistique.

    langchain.document_loaders ou llama_index.readers → classes prêtes pour convertir les documents en “Document objects”

</details> 

---

4. **Découpage (chunking)** : diviser les documents en petits morceaux (ex. 500–1000 tokens) pour améliorer la recherche.

<details>
    <summary><a>Cliquer pour voir la liste des outils de Découpage (chunking)</a></summary>
    Objectif :découper les documents en segments gérables (500–1500 tokens typiquement).

| Outil                                                                              | Description                                        |
| ---------------------------------------------------------------------------------- | -------------------------------------------------- |
| **LangChain TextSplitter** (`RecursiveCharacterTextSplitter`, `TokenTextSplitter`) | Découpe en fonction des tokens ou de la structure. |
| **LlamaIndex NodeParser / SentenceWindowParser**                                   | Segmentations intelligentes avec chevauchement.    |
| **tiktoken** (OpenAI)                                                              | Calcule le nombre de tokens selon le modèle.       |
| **textsplit**, **nltk.sent_tokenize**                                              | Découpage en phrases ou paragraphes simples.       |

🔹 Outils plus avancés
Semantic chunking : semantic-text-splitter, Chonkie (cherche des ruptures sémantiques plutôt que de simples longueurs).

PDF contextual splitters (LangChain UnstructuredPDFLoader avec chunking_strategy).

</details> 

---

<details>
    <summary><a>Cliquer pour voir la liste des outils de Workflow / Orchestration globale</a></summary>
| Type                          | Outils open-source                                  | Description                                                       |
| ----------------------------- | --------------------------------------------------- | ----------------------------------------------------------------- |
| **ETL / pipelines**           | `Airflow`, `Prefect`, `Dagster`, `Luigi`            | Pour planifier et orchestrer les étapes de préparation.           |
| **Frameworks RAG complets**   | `LangChain`, `LlamaIndex`, `Haystack`, `Embedchain` | Offrent ingestion, chunking, embeddings, retrieval et génération. |
| **Connecteurs & intégration** | `DataHub`, `Dolt`, `OpenMetadata`                   | Catalogage et suivi de données.                                   |

</details>

---

### **Bloc 2 — Embeddings et indexation**

#### 1. **Génération d’embeddings** : chaque chunk est transformé en **vecteur numérique** représentant son sens.
   → Modèles d’embeddings : `OpenAI text-embedding-3-large`, `sentence-transformers`, etc.

##### a) Découpage du texte (Chunking)

Avant d’encoder, on divise les documents (chunks) pour éviter de dépasser la longueur maximale d’un embedding.

Paramètres typiques :

    Taille : 500 à 1000 tokens
    Recouvrement : 50–100 tokens (pour ne pas couper les idées)
Outils :

    LangChain.text_splitter
    LlamaIndex.SimpleNodeParser
##### b) Encodage des chunks

Chaque chunk est envoyé à un modèle d’embedding.
| Fournisseur            | Modèle                           | Taille du vecteur | Langues     |
| ---------------------- | -------------------------------- | ----------------- | ----------- |
| OpenAI                 | `text-embedding-3-large`         | 3072              | Multilingue |
| Sentence-Transformers  | `all-MiniLM-L6-v2`               | 384               | Multilingue |
| Cohere                 | `embed-multilingual-v3.0`        | 1024              | Multilingue |
| Mistral / Hugging Face | `intfloat/multilingual-e5-large` | 1024              | Multilingue |

Le résultat est un tableau de vecteurs, un par chunk.

#### 2. **Stockage dans une base vectorielle** (vector store) :

   * Exemples :
---
| Type        | Outil                                              | Description                                              |
| ----------- | -------------------------------------------------- | -------------------------------------------------------- |
| Open Source | **FAISS** (Meta)                                   | Rapide et local, parfait pour POC ou petits projets      |
| Open Source | **Chroma**                                         | Intégré à LangChain, simple et efficace                  |
| Open Source | **Weaviate**, **Qdrant**, **Milvus**               | Scalables, API REST, clustering, filtrage                |
| SaaS        | **Pinecone**, **Vespa**, **Elastic Vector Search** | Prêts à l’emploi, hautes performances, maintenance gérée |
---
</br>
   * Chaque vecteur est stocké avec un identifiant et le texte original.

Chaque entrée (ou document vectorisé) contient :

            {
            "id": "chunk_123",
            "embedding": [0.12, -0.43, 0.78, ...],
            "metadata": {
                "source": "rapport_2024.pdf",
                "page": 12,
                "titre": "Résultats trimestriels"
            },
            "text": "En 2024, le chiffre d'affaires a augmenté de 12 %..."
            }


**Résultat :**
Une base prête à répondre à des requêtes sémantiques (par similarité cosinus, dot product…).

<details>
    <summary><a>Exemple simplifié</a></summary>


        from langchain.text_splitter import RecursiveCharacterTextSplitter
        from langchain.embeddings import OpenAIEmbeddings
        from langchain.vectorstores import FAISS

        # 1. Charger le texte
        text = open("rapport.txt").read()

        # 2. Découpage en chunks
        splitter = RecursiveCharacterTextSplitter(chunk_size=800, chunk_overlap=100)
        docs = splitter.create_documents([text])

        # 3. Génération des embeddings
        embeddings = OpenAIEmbeddings(model="text-embedding-3-large")

        # 4. Création de la base vectorielle
        db = FAISS.from_documents(docs, embeddings)

        # 5. Sauvegarde locale
        db.save_local("index_faiss")


</details>

#### Optimisations et bonnes pratiques:
* Toujours normaliser (norme unitaire) avant de stocker pour des distances cohérentes.
* Filtrage par métadonnées: Permet de restreindre la recherche (ex. source:rapport_2024.pdf).
* Compression / quantization :Réduit la taille mémoire des vecteurs (utile pour millions de documents).
→ Ex. FAISS PQ, INT8 quantization.
* Indexation hiérarchique / approximative
Pour accélérer la recherche sur grands volumes.
→ Ex. FAISS IVF, HNSW (Weaviate, Milvus).
* Recalibration périodique: 
Si les embeddings ou les données changent (nouvelle version du modèle), il faut re-embedder.

---
# Utilisation du RAG

```mermaid
flowchart TD
    A[🙋‍♂️ Question utilisateur] --> B[🔢 Embedding de la question]
    B --> C[🔍 Recherche sémantique\ndans la base vectorielle]
    C --> D[📄 Contexte retrouvé top-k chunks]
    D --> E[🧩 Construction du prompt contexte + question]
    E --> F[🧠 LLM ;GPT, Mistral, etc. génère la réponse]
    F --> G[⚙️ Post-traitement vérification, formatage]
    G --> H[💬 Réponse finale à l’utilisateur]
``` 

### **Bloc 3 — Recherche (Retrieval)**

Objectif

Retrouver, dans la base vectorielle, les morceaux de texte (chunks) les plus pertinents sémantiquement par rapport à une requête utilisateur.
 
#### Étape 1 — Encodage de la requête
le texte de l’utilisateur est converti en embedding (vecteur) avec le même modèle d’embedding utilisé pour la base.

1. La question est **encodée** en vecteur d’embedding.
2. Le moteur vectoriel **retrouve les chunks les plus proches sémantiquement** (top-k résultats).
3. Ces textes sont renvoyés comme **contexte** pour le LLM.
#### Étape 2 — Calcul de similarité
Le vecteur de la requête est comparé à tous les vecteurs stockés dans la base vectorielle.
Les plus proches (top-k) sont sélectionnés.
####  Étape 4 — Sélection et scoring
Le moteur renvoie les top-k résultats avec leur score de similarité.


<details>
    <summary><a>Types de Retrieval (selon la stratégie)</a></summary>

| Type                                 | Description                                                      | Exemple d’usage             |
| ------------------------------------ | ---------------------------------------------------------------- | --------------------------- |
| **Similarity Search (basique)**      | Cherche les vecteurs les plus proches                            | RAG standard                |
| **MMR (Maximal Marginal Relevance)** | Cherche des résultats **diversifiés** pour éviter la redondance  | Résumés ou contextes variés |
| **Hybrid Search**                    | Combine recherche **sémantique + mots-clés**                     | Données très techniques     |
| **Contextual / Re-ranking**          | Réévalue les passages avec un modèle de réévaluation (re-ranker) | Chatbot à haute précision   |
| **Multi-vector Retrieval**           | Utilise plusieurs vecteurs par chunk (titre, résumé, contenu)    | Documents complexes         |

</details>
<details>
    <summary><a>Exemple: Python</a></summary>


        from langchain.embeddings import OpenAIEmbeddings
        from langchain.vectorstores import FAISS

        # Charger la base existante
        db = FAISS.load_local("index_faiss", OpenAIEmbeddings(model="text-embedding-3-large"))

        # Requête de l'utilisateur
        query = "Quel est le budget prévu pour 2025 ?"

        # Recherche des 3 chunks les plus pertinents
        docs = db.similarity_search(query, k=3)

        for d in docs:
            print(d.page_content[:100], "…", d.metadata)

</details>
<details>
    <summary><a>⚙️: Performance et optimisation</a></summary>
✅ Paramètre k

Typiquement entre 3 et 10 résultats. Trop peu → contexte incomplet. Trop → dilution du sens.

✅ Indexation ANN (Approximate Nearest Neighbor)

Utilisée dans FAISS, Weaviate, Milvus pour accélérer la recherche à grande échelle (millions de vecteurs).

✅ Filtrage avant scoring

Réduit les calculs si on sait déjà quelle source viser.

✅ Caching

Stocker les derniers résultats pour éviter de recalculer sur les requêtes fréquentes.

✅ Re-ranking (avec un modèle de reranker)

Améliore la qualité des résultats après le retrieval.
Ex. modèle cross-encoder/ms-marco-MiniLM-L-6-v2 (Hugging Face).

</details>
---

### **Bloc 4 — Construction du prompt**
Objectif

Créer un prompt enrichi et structuré qui :
* Contient le contexte pertinent trouvé par le moteur vectoriel,
* Intègre la question de l’utilisateur,
* Ajoute des instructions de comportement au modèle (pour éviter les hallucinations ou hors-sujet).

| Entrées                        | Sortie                              |
| ------------------------------ | ----------------------------------- |
| 🔹 Question utilisateur        | 🔹 Prompt complet (texte structuré) |
| 🔹 Contextes textuels (chunks) |                                     |
| 🔹 Instructions système        |                                     |

#### Structure typique d’un prompt RAG
##### A — Instructions système
partie directive : elle définit le rôle du LLM et son comportement.

Exemple:

        Tu es un assistant intelligent spécialisé en gestion financière.
        Réponds uniquement avec les informations contenues dans le contexte.
        Si la réponse n’est pas présente, dis "Je ne sais pas."

##### B — Contexte (provenant du Retrieval)
* fragments de texte (chunks) retournés par le moteur vectoriel (Bloc 3).
* insérés directement dans le prompt, souvent sous forme de liste numérotée ou de section “Contexte”.

Exemple :

        Contexte :
        1. Le budget total pour 2025 est de 18,5 millions d’euros (source : rapport_2025.pdf, page 12)
        2. Les dépenses prévues atteignent 18 millions d’euros, principalement pour la R&D (annexe_budget.pdf)
##### C — Question utilisateur
requête originale de l’utilisateur, ajoutée à la fin pour guider la génération.

Exemple :

        Question : Quel est le budget prévu pour 2025 ?
#### Approches de construction
##### a) Prompt simple (concatenation)
La plus directe : on assemble les trois blocs texte.

* Avantage : facile à mettre en œuvre
* Inconvénient : moins flexible pour les prompts longs
##### b) Templates dynamiques (avec LangChain / LlamaIndex)
* Permet de gérer des prompts dynamiques via des variables.

Exemple :

        from langchain.prompts import PromptTemplate

        template = """
        Tu es un assistant intelligent.
        Réponds uniquement avec le contexte fourni.
        Si tu ne sais pas, dis "Je ne sais pas."

        Contexte :
        {context}

        Question :
        {question}
        """

        prompt = PromptTemplate.from_template(template)
        final_prompt = prompt.format(context=docs_text, question=user_query)



##### c) Few-shot Prompting (avec exemples)
* On ajoute quelques exemples de questions / réponses correctes pour guider le style de réponse.

Exemple : 

        Q : Quelle est la date de sortie du produit X ?
        R : Le produit X est sorti en janvier 2023.

        ---

        Contexte :
        {context}

        Question : {question}


##### d) Chain of Thought (raisonnement guidé)
encourager le modèle à expliquer son raisonnement

        Explique ton raisonnement étape par étape avant de donner la réponse finale.
⚠️ → peu augmenté la longueur du prompt et le coût.

<details>
    <summary><a>⚙️: Performance et optimisation</a></summary>
✅ Limiter le nombre de chunks

Trop d’informations diluent la pertinence.

Mieux vaut 3–5 bons contextes que 15 passages vagues.

✅ Nettoyer les chunks

Supprimer métadonnées inutiles, caractères étranges, ou tableaux bruts.

✅ Inclure les sources

Permet au LLM de citer ses références (“d’après rapport_2025.pdf, page 12”).

✅ Contrôler le ton / style

Par le system prompt (“réponds de manière professionnelle et concise”).

✅ Tester et affiner

Le prompt optimal dépend du modèle et du domaine (technique, juridique, médical…).
</details>

<details>
    <summary><a>Example : Python</a></summary>


        from langchain.chat_models import ChatOpenAI
        from langchain.prompts import PromptTemplate

        # Supposons que `docs` contient les chunks pertinents
        context = "\n\n".join([d.page_content for d in docs])

        template = """
        Tu es un assistant financier.
        Utilise uniquement les informations du contexte pour répondre.
        Si la réponse n'est pas dans le contexte, réponds : "Je ne sais pas."

        Contexte :
        {context}

        Question :
        {question}

        Réponse :
        """

        prompt = PromptTemplate.from_template(template)

        model = ChatOpenAI(model="gpt-4o-mini")
        response = model.invoke(prompt.format(context=context, question="Quel est le budget prévu pour 2025 ?"))

        print(response.content)

</details>

---

### **Bloc 5 — Génération (LLM)**

Le **LLM** (GPT, Mistral, Claude, etc.) lit le prompt enrichi et :

* Fait du raisonnement naturel
* Rédige une réponse cohérente et factuelle
* Peut citer les sources ou formater la réponse selon les besoins
<details>
    <summary><a>Paramètres importants</a></summary>

<br>🔸 temperature (0–1)
* Contrôle la créativité du modèle.
* Valeur basse (0–0.3) → réponses plus déterministes et fidèles au contexte.
* Valeur haute (0.7–1.0) → plus de variété, mais plus de risque d’hallucination.
<br>  🧭 En RAG, on privilégie souvent temperature = 0.2–0.4 pour la précision.
* max_tokens
<br>  Définit la longueur maximale de la réponse.
<br>  Utile pour éviter des réponses trop longues (ou incomplètes si trop court).
<br>🔸 top_p et top_k
*  Contrôlent la diversité lexicale (sampling nucleus/top-k).
*  Souvent laissés par défaut en RAG, sauf besoin créatif.
<br>🔸 system prompt
* Définit la personnalité et les règles strictes du modèle.
* Très important pour réduire les hallucinations :
</details>

<details>
    <summary><a>Bonnes pratiques pour la génération RAG</a></summary>

✅ Toujours guider le modèle

Un LLM sans contrainte risque d’inventer du contenu.

Exemple : “Réponds uniquement avec le contexte fourni” réduit les erreurs factuelles.

✅ Inclure les sources

Si possible, rappeler la provenance (“d’après rapport_2025.pdf, page 12”).

✅ Limiter la taille du contexte

Trop de contexte → le modèle perd la concentration (perte de focus contextuel).

✅ Adapter le ton

Par prompt : professionnel, académique, pédagogique, etc.

✅ Utiliser un modèle adapté

Cas d’usage	Modèle conseillé
Conversationnel général	GPT-4o / Claude-3.5 / Mistral Large
Multilingue	Cohere, E5, GPT-4o
Privé/local	Llama-3.1, Mixtral, Phi-3-mini

</details>

<details>
    <summary><a>Example : Python</a></summary>

        from openai import OpenAI

        client = OpenAI()

        prompt = """
        Tu es un assistant financier. Réponds uniquement en te basant sur le contexte suivant.
        Si la réponse n'y figure pas, dis "Je ne sais pas."

        Contexte :
        Le budget total pour 2025 est de 18,5 millions d’euros, dont 60 % pour la R&D.

        Question :
        Quel est le budget total pour 2025 ?
        """

        response = client.chat.completions.create(
            model="gpt-4o-mini",
            messages=[{"role": "user", "content": prompt}],
            temperature=0.3,
            max_tokens=200
        )

        print(response.choices[0].message.content)

</details>

---

### **Bloc 6 — Post-traitement**

Une fois la réponse générée :

* **Nettoyage ou formatage** (JSON, texte, Markdown…)
* **Filtrage / validation** (vérification de faits, détection d’hallucinations)
* **Citation des sources** (mapping du texte au chunk d’origine)

---

## 2. **Déploiement**

Le RAG complet est intégré dans une **application** :

* Chatbot (interne, client, support)
* Assistant de recherche
* Analyse de documents
* Outil interne (knowledge assistant)

**Infrastructures typiques :**

* Backend en Python (FastAPI, Flask)
* Frontend (React, Streamlit)
* Orchestration avec `LangChain` / `LlamaIndex`
* Cloud : Azure, AWS, GCP

---


## Vue d’ensemble simplifiée (chaîne RAG)

```
[Documents bruts]
     ↓
[Nettoyage + Chunking]
     ↓
[Embeddings]
     ↓
[Base vectorielle]
     ↓
   (Question)
     ↓
[Recherche sémantique]
     ↓
[Contexte + Prompt]
     ↓
[LLM → Réponse]
     ↓
[Post-traitement / Affichage]
```

---
