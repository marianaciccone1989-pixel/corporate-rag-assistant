from src.brain_engine import BrainEngine


def run_test():

    try:

        engine = BrainEngine()

        query = "What is a Vector Database according to the document?"

        print("Query:", query)

        answer = engine.get_answer(query)

        print("\nAI RESPONSE:\n")

        print(answer)

    except Exception as e:

        print("Error:", e)


if __name__ == "__main__":

    run_test()