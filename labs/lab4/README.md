# Laboratory work 4: hybrid search in a vector database

Goal: build a hybrid search service on a vector database and measure its quality.

## Task

1. Deploy a vector database. Qdrant (https://qdrant.tech/) is an example. Use a local or a Docker install.
2. Select a dataset and create a collection. FiQA (https://huggingface.co/datasets/mteb/fiqa) is an example.
3. Vectorize the documents with two models:
   - a semantic model, for example your trained model from lab 3;
   - a lexical model, for example BM25 (https://qdrant.tech/documentation/edge/edge-bm25/).
4. Load both vector sets into the collection.
5. Tune search speed and quality for your machine. Start with the default settings.
6. Measure hybrid search quality for alpha from 0 to 1 with step 0.1.

Plot or tabulate quality against alpha. You do not need many requests per alpha value. You can write the fusion code and do the calculation by hand, outside the database.

## Report

- the database setup and the collection schema;
- the models and the vector parameters;
- the quality table or plot for each alpha;
- the chosen alpha and the reason for it.
