import dspy
from rag_demo.tasks import RAG
from rag_demo.vector import QdrantDB
from rag_demo import envs

import gradio as gr

lm = dspy.LM(envs.LM_MODEL_NAME, api_key="asdasds", api_base=envs.LM_BASE_URL)
dspy.configure(lm=lm)


qdrantdb_url = envs.QDRANT_DB_URL
qdrantdb_collection_name = envs.QDRANT_DB_COLLECTION_NAME

qdb = QdrantDB(
    qdrantdb_collection_name, qdrantdb_url
)

rag = RAG(qdb)

def replyfunc(message, history):
    result = rag(question=message).answer
    return result

gr.ChatInterface(
    fn=replyfunc,
    type="messages"
).launch()

