"""CLI entrypoint for asking questions against the local RAG pipeline."""

import argparse

from rag_demo.pipeline import ask


def main() -> None:
    """Parse a user question and send it to the shared pipeline."""
    parser = argparse.ArgumentParser(description="Ask the RAG demo a question.")
    parser.add_argument("question", help="Question to ask about the indexed book.")
    args = parser.parse_args()

    response = ask(args.question)
    print(response.answer)


if __name__ == "__main__":
    main()
