# RAG technical test

## Requirements to run

Note: You will need to have a locally deployed LM and Embedding model compatible with the openai API. Alternatively,
you can just use any openAI-compatible API (including openai api ofc) and replace the URLs in the .env, but you will need to configure the access token / auth token yourself by adding a `OPENAI_API_KEY` ENV variable. I never tested it with actual openai API so you might need to change more than just that.

### Setting up env
Use UV. You just need to run `uv sync` and the dependencies will be installed.

### Setting up Qdrant
Just follow the local quickstart intructions in the [official docs](https://qdrant.tech/documentation/quickstart/). 

### Indexing the document
I put the document in the docs/rules_doc.pdf. It is unchanged and you are welcome to check. After setting up the dependencies and having Qdrant running, you just need to run scripts/document_preprocess.py as follows:
```
uv run scripts/document_preprocess.py
```

In practice this should be a step in the ingestion pipeline done using scheduled batching jobs but for this demo this will do.

### Running

You may check the Qdrant DB to ensure the document has been succesfully upserted. Then you can just run
```
uv run main.py
```

And open the link to access the gradio frontend.

### Evaluation

The evaluation data has been provided in `data/evaluation.txt`, if you want to use your own evaluation data you can use the same format to create your own evaluation data

To run evaluation, just run 

```
uv run evaluate.py
```

And wait. You can adjust / see how the metrics are defined in `rag_demo/metrics.py`

You will something like this:
```
=========================== METRICS ===========================
faithfulness: 0.8710
answer_relevance: 0.7290
answer_similarity: 0.8613
retrieval_relevance: 0.2130
retrieval_recall: 0.8226
===============================================================
```

### Training
As i mentioned, DSPy allows automated prompt optimization. I did not prepare a separate training data so you can just use the evaluation data to train on. In practice training and evaluation data should be separated as it is the norm in Machine Learning. It is highly advisable to use a much larger and better LLM to optimize the prompts. You can set up the `TEACHER_LM_URL` and `TEACHER_LM_MODEL_NAME` in the .env file to point to an openai API compatible endpoint (or even the openai api yourself). After you are finished training, set the `TRAINED_PROGRAM` variable in .env to point to the saved path then re-run evaluation

to train, first set the `TRAINED_PROGRAM` env variable in the .env to point to a file, then run
```
uv run train.py
```

depending on your setup it might take a short time or a long time. Consider using a 3rd party API if you really want to do  training.