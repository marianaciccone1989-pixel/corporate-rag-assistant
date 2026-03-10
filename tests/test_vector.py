from src.data_loader import DataLoader
from src.vector_store_manager import VectorStoreManager


def run_test():

    loader = DataLoader("data")

    chunks = loader.process_data()

    manager = VectorStoreManager()

    print("Creating FAISS index...")

    manager.create_vector_store(chunks)

    print("Vector database created.")

    query = "What is RAG?"

    results = manager.search_similarity(query, k=1)

    if results:

        print("\nSimilarity search success:\n")

        print(results[0].page_content[:300])

    else:

        print("No results found.")


if __name__ == "__main__":

    run_test()