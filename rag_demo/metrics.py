import dspy
from pydantic import BaseModel, Field


class InformationRelevance(BaseModel):
    information: str = Field(description="Extracted atomic information")
    is_relevant: bool = Field(
        description="Is the information relevant to the criteria?"
    )


class Faithfulness(dspy.Signature):
    """Evaluate whether the answer is faithful to the given context/sources."""

    context: str = dspy.InputField()
    answer: str = dspy.InputField()
    score: float = dspy.OutputField(
        desc="Faithfulness score from 0-5, where 5 means completely faithful and 0 means context is completely disregarded."
    )
    reasoning: str = dspy.OutputField(
        desc="Reasoning behind the score throughout the process"
    )


class AnswerRelevance(dspy.Signature):
    """Evaluate how relevant the answer is to the original question."""

    question: str = dspy.InputField()
    answer: str = dspy.InputField()
    score: float = dspy.OutputField(
        desc="Relevance score from 0-5, where 5 means highly relevant"
    )
    reasoning: str = dspy.OutputField(
        desc="Reasoning behind the score throughout the process"
    )


class AnswerSimilarity(dspy.Signature):
    """Determine the similarity in meaning and content of two answers of the same question"""

    question: str = dspy.InputField()
    answer1: str = dspy.InputField()
    answer2: str = dspy.InputField()
    score: float = dspy.OutputField(
        desc="Similarity score between 0-5, 5 means the meaning and content is the same even if the text is different"
    )
    reasoning: str = dspy.OutputField(
        desc="Reasoning behind the score throughout the process"
    )


class RetrievalRelevance(dspy.Signature):
    """extract atomic informations from the context. Then determine if each are relevant to the question or not"""

    question: str = dspy.InputField()
    context: list[str] = dspy.InputField()
    informations: list[InformationRelevance] = dspy.OutputField(
        desc="list of atomic information from the context and their relevance to the question"
    )


class RetrievalRecall(dspy.Signature):
    """extract atomic information from the expected answer and determine if each of them are represented in the retrieved context or not"""

    expected_answer: str = dspy.InputField()
    context: list[str] = dspy.InputField()
    informations: list[InformationRelevance] = dspy.OutputField(
        desc="list of atomic information from the answer and whether it is represented by the context or not"
    )


def calculate_faithfulness(example, pred, trace=None) -> float:
    faithfulness_score = dspy.ChainOfThought(Faithfulness)(
        context=pred.context, answer=pred.answer
    ).score
    return faithfulness_score / 5


def calculate_answer_relevance(example, pred, trace=None) -> float:
    relevance_score = dspy.ChainOfThought(AnswerRelevance)(
        question=example.question, answer=pred.answer
    ).score
    return relevance_score / 5


def calculate_answer_similarity(example, pred, trace=None) -> float:
    similarity_score = dspy.ChainOfThought(AnswerSimilarity)(
        question=example.question, answer1=example.answer, answer2=pred.answer
    ).score
    return similarity_score / 5


def calculate_retrieval_relevance(example, pred, trace=None) -> float:
    information_list = dspy.ChainOfThought(RetrievalRelevance)(
        question=example.question, context=pred.context
    ).informations
    n_infos = len(information_list)
    total_relevant = sum([info.is_relevant for info in information_list])
    return total_relevant / (n_infos + 1e-6)


def calculate_retrieval_recall(example, pred, trace=None) -> float:
    information_list = dspy.ChainOfThought(RetrievalRecall)(
        expected_answer=example.answer, context=pred.context
    ).informations
    n_infos = len(information_list)
    total_relevant = sum([info.is_relevant for info in information_list])
    return total_relevant / (n_infos + 1e-6)


def calculate_metrics(example, pred, trace=None, verbose_mode=False) -> float | dict:
    faithfulness = calculate_faithfulness(example, pred)
    answer_relevance = calculate_answer_relevance(example, pred)
    answer_similarity = calculate_answer_similarity(example, pred)
    retrieval_relevance = calculate_retrieval_relevance(example, pred)
    retrieval_recall = calculate_retrieval_recall(example, pred)
    if verbose_mode:
        return {
            "faithfulness": faithfulness,
            "answer_relevance": answer_relevance,
            "answer_similarity": answer_similarity,
            "retrieval_relevance": retrieval_relevance,
            "retrieval_recall": retrieval_recall,
        }
    total = (
        faithfulness
        + answer_relevance
        + answer_similarity
        + retrieval_relevance
        + retrieval_recall
    )
    if trace is not None:
        return total
    return total / 5
