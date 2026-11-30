"""Retrieve sections from Chroma and answer with Groq. Run for a terminal chat."""
import os
import subprocess
import chromadb
from groq import Groq
from sentence_transformers import SentenceTransformer
from ingest import MODEL, DB_DIR

LLM = "openai/gpt-oss-120b"
K = 4
NOT_COVERED = "Not covered in these Acts."
SYSTEM = f"""You answer questions about two Nepali laws: the Labour Act 2017 and the Consumer Protection Act 2018.
Use ONLY the numbered excerpts provided. Cite every claim as (Act name, Section N).
If the excerpts do not contain the answer, reply exactly: "{NOT_COVERED}"
Be concise. Do not give legal advice beyond what the text says."""

_model = SentenceTransformer(MODEL)
_col = chromadb.PersistentClient(DB_DIR).get_collection("laws")
_groq = None


def _key():
    # The key lives in the Windows *user* env; a shell started earlier may not have it.
    key = os.environ.get("GROQ_API_KEY")
    if not key and os.name == "nt":
        key = subprocess.run(
            ["powershell", "-NoProfile", "-Command",
             "[Environment]::GetEnvironmentVariable('GROQ_API_KEY','User')"],
            capture_output=True, text=True).stdout.strip()
    if not key:
        raise RuntimeError("GROQ_API_KEY is not set")
    return key


def retrieve(question, k=K):
    # bge models want this prefix on queries (not on documents)
    q = _model.encode("Represent this sentence for searching relevant passages: " + question,
                      normalize_embeddings=True).tolist()
    r = _col.query(query_embeddings=[q], n_results=k)
    return [dict(text=d, distance=dist, **m)
            for d, m, dist in zip(r["documents"][0], r["metadatas"][0], r["distances"][0])]


def ask(question, k=K):
    global _groq
    hits = retrieve(question, k)
    context = "\n\n".join(f"[{i + 1}] {h['act']}, Section {h['section']} ({h['title']}):\n{h['text']}"
                          for i, h in enumerate(hits))
    _groq = _groq or Groq(api_key=_key(), max_retries=6)  # free tier has per-minute limits; SDK backs off on 429
    resp = _groq.chat.completions.create(
        model=LLM, temperature=0,
        messages=[{"role": "system", "content": SYSTEM},
                  {"role": "user", "content": f"Excerpts:\n{context}\n\nQuestion: {question}"}])
    return resp.choices[0].message.content.strip(), hits


if __name__ == "__main__":
    import sys
    sys.stdout.reconfigure(encoding="utf-8")  # Windows console chokes on some model output chars
    print("Ask about the Labour Act 2017 / Consumer Protection Act 2018. Not legal advice. Ctrl+C to quit.")
    while True:
        q = input("\n> ").strip()
        if q:
            answer, hits = ask(q)
            print("\n" + answer)
            print("Sources:", ", ".join(f"{h['act']} s.{h['section']} (p.{h['page']})" for h in hits))
