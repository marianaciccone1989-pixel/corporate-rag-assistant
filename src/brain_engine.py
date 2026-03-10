from langchain_ollama import ChatOllama
from langchain_core.prompts import ChatPromptTemplate
from src.vector_store_manager import VectorStoreManager
from sentence_transformers import CrossEncoder
import os


class BrainEngine:
    def __init__(self):
        self.vector_manager = VectorStoreManager()
        self.vector_db = self.vector_manager.load_vector_store()

        self.llm = ChatOllama(
            model="llama3.2:1b",
            temperature=0,
        )

        # RERANK MODEL
        self.reranker = CrossEncoder(
            "cross-encoder/ms-marco-MiniLM-L-6-v2",
            max_length=512
        )

        self.prompt = ChatPromptTemplate.from_template(
"""
You are a strictly obedient AI assistant. 
Use ONLY the context provided below to answer the question. 
If the answer is not explicitly mentioned in the context, say: "I don't know based on the document."

CONTEXT:
{context}

QUESTION:
{question}

ANSWER:
"""
        )

    def _format_docs(self, docs):
        return "\n\n".join(doc.page_content for doc in docs)

    def get_answer(self, query: str):

        docs_with_scores = self.vector_db.similarity_search_with_score(query, k=5)

        if not docs_with_scores:
            return {
                "answer": "I don't know based on the document.",
                "sources": []
            }

        best_score = docs_with_scores[0][1]

        print(f"\n[DEBUG] Score: {best_score:.4f} | Query: {query}")

        if best_score > 1.45:
            return {
                "answer": "I'm sorry, I couldn't find information about that in the documents.",
                "sources": []
            }

        docs = [doc for doc, score in docs_with_scores]

        # -------- RERANKING --------

        pairs = [[query, doc.page_content] for doc in docs]

        scores = self.reranker.predict(pairs)

        reranked = sorted(
            zip(scores, docs),
            key=lambda x: x[0],
            reverse=True
        )

        docs = [doc for score, doc in reranked][:2]

        # ---------------------------

        context = self._format_docs(docs)

        prompt = self.prompt.invoke({
            "context": context,
            "question": query
        })

        response = self.llm.invoke(prompt)

        sources = []

        for doc in docs:

            source = doc.metadata.get("source", "unknown")
            source = os.path.basename(source)

            page = doc.metadata.get("page", "unknown")

            sources.append(f"{source} (page {page})")

        return {
            "answer": response.content,
            "sources": list(set(sources))
        }