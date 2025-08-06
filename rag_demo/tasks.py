import dspy

from rag_demo.vector import VectorDB


class IsSearchRequired(dspy.Signature):
    """given a user question, determine if it requires searching the company rules database"""

    question: str = dspy.InputField()
    need_search: bool = dspy.OutputField()


class GenerateRetrievalQuery(dspy.Signature):
    """given user question, generate search queries in Indonesian language to look up for required information"""

    question: str = dspy.InputField()
    query: str = dspy.OutputField()


class RetrievalAugmentedGeneration(dspy.Signature):
    """given user question and retrieved context, answer the user's query. Say you cannot answer if the retrieved context cannot provide information to answer the query. Use Indonesian language"""

    question: str = dspy.InputField()
    context: list[str] = dspy.InputField()
    answer: str = dspy.OutputField()


class CasualChat(dspy.Signature):
    """reply the user's casual chat in an upbeat attentive way in Indonesian language"""

    user_chat: str = dspy.InputField()
    answer: str = dspy.OutputField()


class RAG(dspy.Module):
    def __init__(self, search: VectorDB):
        self._search_required = dspy.Predict(IsSearchRequired)
        self._generate_query = dspy.Predict(GenerateRetrievalQuery)
        self._generate = dspy.ChainOfThought(RetrievalAugmentedGeneration)
        self._casualchat = dspy.Predict(CasualChat)
        self._search = search

    def forward(self, question: str):
        is_search_required = self._search_required(question=question).need_search
        if not is_search_required:
            casual_chat_answer = self._casualchat(user_chat=question)
            return dspy.Prediction(answer=casual_chat_answer.answer, context=[])
        query = self._generate_query(question=question).query
        context = self._search.search(query)
        answer = self._generate(question=question, context=context)
        return dspy.Prediction(answer=answer.answer, context=context)
            
