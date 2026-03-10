import os

from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS


class VectorStoreManager:

    def __init__(self, index_path: str = "faiss_index"):

        self.index_path = index_path

        self.embeddings = HuggingFaceEmbeddings(
            model_name="sentence-transformers/all-MiniLM-L6-v2"
        )

    def create_vector_store(self, chunks):

        vector_db = FAISS.from_documents(
            chunks,
            self.embeddings,
        )

        vector_db.save_local(self.index_path)

        return vector_db

    def load_vector_store(self):

        if not os.path.exists(self.index_path):

            raise FileNotFoundError(
                "FAISS index not found. Run test_vector.py first."
            )

        vector_db = FAISS.load_local(
            self.index_path,
            self.embeddings,
            allow_dangerous_deserialization=True,
        )

        return vector_db

    def search_similarity(self, query, k=3):

        vector_db = self.load_vector_store()

        results = vector_db.similarity_search(query, k=k)

        return results