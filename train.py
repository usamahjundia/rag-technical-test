import dspy
from rag_demo.tasks import RAG
from rag_demo.vector import QdrantDB
from rag_demo.metrics import calculate_metrics
from rag_demo import envs
from evaluate import read_and_load_examples

import gradio as gr

if not envs.TRAINED_PROGRAM:
    print("PLEASE SET THE TRAINED_PROGRAM ENV VARIABLE IN THE .env FILE")
    exit()

lm = dspy.LM(envs.LM_MODEL_NAME, api_key="asdasds", api_base=envs.LM_BASE_URL)
dspy.configure(lm=lm)

if envs.TEACHER_LM_MODEL_NAME and envs.TEACHER_LM_URL:
    teacher_lm = dspy.LM(envs.TEACHER_LM_MODEL_NAME, api_key="asdasd", api_base=envs.TEACHER_LM_URL)
else:
    teacher_lm = lm


qdrantdb_url = envs.QDRANT_DB_URL
qdrantdb_collection_name = envs.QDRANT_DB_COLLECTION_NAME

qdb = QdrantDB(
    qdrantdb_collection_name, qdrantdb_url
)

rag = RAG(qdb)

example_dir = "data/evaluation_data.txt"

loaded_examples = read_and_load_examples(example_dir)

kwargs = dict(teacher_settings=dict(lm=teacher_lm), prompt_model=lm)
optimizer = dspy.MIPROv2(metric=calculate_metrics, auto="medium", **kwargs)

kwargs = dict(requires_permission_to_run=False, max_bootstrapped_demos=4, max_labeled_demos=4)
optimized_module = optimizer.compile(rag, trainset=loaded_examples, **kwargs)
optimized_module.save(envs.TRAINED_PROGRAM)
