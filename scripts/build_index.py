"""Build the local vector index for the demo corpus."""

from rag_demo.pipeline import build_index


def main() -> None:
    """Run the index build entrypoint."""
    build_index()


if __name__ == "__main__":
    main()
