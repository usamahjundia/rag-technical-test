import dspy
from rag_demo.tasks import RAG
from rag_demo.vector import QdrantDB

import gradio as gr

lm = dspy.LM("openai/qwen3-4b", api_key="asdasds", api_base="http://127.0.0.1:8080")
dspy.configure(lm=lm)


qdrantdb_url = "http://localhost:6333"
qdrantdb_collection_name = "rule_rag"

qdb = QdrantDB(
    qdrantdb_collection_name, qdrantdb_url
)

rag = RAG(qdb)

def replyfunc(message, history):
    result = rag(user_query=message).answer
    return result

gr.ChatInterface(
    fn=replyfunc,
    type="messages"
).launch()

