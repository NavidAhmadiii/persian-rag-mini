import argparse
from config import MAX_DOCS, CHROMA_PATH, TOP_K
from data_loader import load_documents
from chunker import chunk_documents
from embedder import embed_texts
from store import build_chroma, retrieve, retrieve_scratch
from generator import build_prompt, generate
from evaluator import evaluate


def stage_ingest():
    print(" Stage 1: Loading documents...")
    docs = load_documents(MAX_DOCS)
    print(f" Loaded {len(docs)} documents")
    return docs


def stage_chunk(docs):
    print("  Stage 2: Chunking...")
    chunks = chunk_documents(docs)
    print(f" Generated {len(chunks)} chunks")
    return chunks


def stage_embed_and_store(chunks):
    print(" Stage 3: Embedding...")
    texts = [c["text"] for c in chunks]
    embeddings = embed_texts(texts)
    print(f" Embedding shape: {embeddings.shape}")

    print("💾 Stage 4: Storing in Chroma...")
    build_chroma(chunks, embeddings)
    print(f" Stored at {CHROMA_PATH}")
    return embeddings


def sanity_check(chunks, embeddings, query="پایتخت ایران کجاست؟"):
    """Compare Chroma vs NumPy retrieval on one query — for sanity and learning.

    Note: the query is Persian because the corpus (neumarco/fa) is Persian.
    An English query here would test cross-lingual retrieval, not the real scenario.
    """
    print("\n Comparing Chroma vs NumPy on a sample query:")
    chroma_res = retrieve(query)["documents"][0][:3]
    scratch_res = retrieve_scratch(query, embeddings, chunks, top_k=3)

    print("\nChroma top-3:")
    for r in chroma_res:
        print(f"  - {r[:80]}...")

    print("\nNumPy top-3:")
    for r, s in scratch_res:
        print(f"  - {r['text'][:80]}... (score={s:.3f})")


def stage_query(query: str, top_k: int = TOP_K, use_llm: bool = True):
    print(f"\n Query: {query}")
    res = retrieve(query, top_k=top_k)
    docs = res["documents"][0]

    for i, d in enumerate(docs, 1):
        print(f"\n[{i}] {d[:200]}...")

    if use_llm:
        print("\n Generating answer with Ollama...")
        answer = generate(build_prompt(query, docs))
        print(f"\n Answer:\n{answer}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--stage",
        default="all",
        choices=["all", "build", "query", "eval"],
        help="Pipeline stage to run",
    )
    parser.add_argument(
        "--query",
        default=None,
        help="Query string for the `query` stage (Persian, matching the corpus)",
    )
    parser.add_argument(
        "--no-llm",
        action="store_true",
        help="Retrieval only; skip LLM generation",
    )
    args = parser.parse_args()

    if args.stage == "eval":
        print(evaluate())
        return

    if args.stage == "query":
        # Default query is Persian because the corpus is Persian.
        stage_query(
            args.query or "پایتخت ایران کجاست؟",
            use_llm=not args.no_llm,
        )
        return

    # stage = "build" or "all"
    docs = stage_ingest()
    chunks = stage_chunk(docs)
    embeddings = stage_embed_and_store(chunks)
    sanity_check(chunks, embeddings)
    print("\n Index build complete.")

    if args.stage == "all":
        stage_query("پایتخت ایران کجاست؟", use_llm=not args.no_llm)


if __name__ == "__main__":
    main()
