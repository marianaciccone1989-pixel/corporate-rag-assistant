from src.data_loader import DataLoader


def run_test():

    loader = DataLoader("data")

    try:

        chunks = loader.process_data()

        print(f"Success. Total chunks: {len(chunks)}")

        if chunks:

            print("\nExample chunk:\n")

            print(chunks[0].page_content[:300])

    except Exception as e:

        print("Error:", e)


if __name__ == "__main__":

    run_test()