"""Evaluation script for questions.json with before/after reranking comparison."""

import json
from pathlib import Path

from app.config import get_settings
from app.services import AnswerService, EmbeddingService, RetrievalService, VectorStore


def main() -> None:
    """Run all questions in questions.json and report retrieval + answer scores."""
    settings = get_settings()
    questions_path = Path("questions.json")
    questions = json.loads(questions_path.read_text(encoding="utf-8"))

    embedding_service = EmbeddingService(settings)
    vector_store = VectorStore(settings)
    retrieval_service = RetrievalService(settings, embedding_service, vector_store)
    answer_service = AnswerService(settings)

    before_source_hits = 0
    after_source_hits = 0
    answerable_items = [q for q in questions if q["answerable"]]
    answerable_correct = 0

    print("=== Tavor Trail Gear RAG Evaluation ===\n")
    for item in questions:
        qid = item["id"]
        question = item["question"]
        expected_doc = item["source_document"]
        expected_answerable = item["answerable"]

        before_chunks = retrieval_service.retrieve(question, top_k=5, use_rerank=False)
        after_chunks = retrieval_service.retrieve(question, top_k=5, use_rerank=True)
        response = answer_service.generate_answer(question, after_chunks)

        before_docs = [c.chunk.source_document for c in before_chunks]
        after_docs = [s.document for s in response.sources]

        if expected_doc is not None:
            if expected_doc in before_docs:
                before_source_hits += 1
            if expected_doc in after_docs:
                after_source_hits += 1

        is_answerable_match = response.answerable == expected_answerable
        if is_answerable_match and (expected_doc is None or expected_doc in after_docs):
            answerable_correct += 1

        print(f"[{qid}] ({item['language']}) {question}")
        print(f"  Expected doc : {expected_doc} | answerable={expected_answerable}")
        print(f"  Before rerank: {before_docs}")
        print(f"  After rerank : {[c.chunk.source_document for c in after_chunks]}")
        print(f"  Answerable   : {response.answerable} (match={is_answerable_match})")
        print(f"  Answer       : {response.answer}")
        print(f"  Sources used : {after_docs}\n")

    total_q = len(questions)
    total_with_source = len(answerable_items)
    print("=== Summary ===")
    print(f"Retrieval source hit BEFORE reranking : {before_source_hits}/{total_with_source}")
    print(f"Retrieval source hit AFTER reranking  : {after_source_hits}/{total_with_source}")
    print(f"Overall end-to-end score              : {answerable_correct}/{total_q}")


if __name__ == "__main__":
    main()
