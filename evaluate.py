from dspy import Example

from rag_demo.tasks import RAG
from rag_demo.metrics import calculate_metrics
from tqdm import tqdm

def read_and_load_examples(example_dir: str) -> list[Example]:
    with open(example_dir, "r") as f:
        lines = f.read().splitlines()
    examples = []
    last_q = None
    for line in lines:
        line = line.strip()
        if not line:
            continue
        text = line[3:]
        if line.startswith("Q"):
            last_q = text
        elif line.startswith("A"):
            if last_q is None:
                raise ValueError(f"No Question for answer {text}")
            examples.append(
                Example(question=last_q, answer=text).with_inputs("question")
            )
            last_q = None
    return examples

def evaluate_rag(examples: list[Example], module: RAG):
    metrics_all = dict()
    for example in tqdm(examples):
        pred = module(question=example.question)
        metrics = calculate_metrics(example, pred, verbose_mode=True)
        for key in metrics.keys():
            metrics_all.setdefault(key, []).append(metrics[key])
    print("=========================== METRICS ===========================")
    for key in metrics_all.keys():
        print(f"{key}: {sum(metrics_all[key])/len(metrics_all[key]):.4f}")
    print("===============================================================")

if __name__ == "__main__":
    import dspy
    from rag_demo.vector import QdrantDB
    from rag_demo import envs
    import os
    lm = dspy.LM(envs.LM_MODEL_NAME, api_key="asdasds", api_base=envs.LM_BASE_URL)
    dspy.configure(lm=lm)


    qdrantdb_url = envs.QDRANT_DB_URL
    qdrantdb_collection_name = envs.QDRANT_DB_COLLECTION_NAME

    qdb = QdrantDB(
        qdrantdb_collection_name, qdrantdb_url
    )

    rag = RAG(qdb)
    if os.path.exists(envs.TRAINED_PROGRAM):
        rag.load(envs.TRAINED_PROGRAM)
    examples = read_and_load_examples("data/evaluation_data.txt")
    evaluate_rag(examples, rag)
        