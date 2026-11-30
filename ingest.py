"""Extract the two Acts from PDF, chunk by law section, embed, store in Chroma."""
import re
import chromadb
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer

ACTS = {
    "Labour Act 2017": "data/labour_act_2017.pdf",
    "Consumer Protection Act 2018": "data/consumer_protection_act_2018.pdf",
}
MODEL = "BAAI/bge-small-en-v1.5"
DB_DIR = "chroma_db"
MAX_CHARS = 2500  # long sections are split into parts so one chunk stays focused

# "12. Title:" at line start. Wrapped lines can also start with a number,
# so a heading only counts if its number is the next expected section.
HEAD = re.compile(r"^\s*(\d{1,3})\s*\.\s+([A-Z][^:]{2,200}?)\s*:", re.M)
JUNK = re.compile(r"^\s*(www\.lawcommission\.gov\.np|\d{1,3})\s*$", re.M)


def clean(text):
    text = JUNK.sub("", text)
    text = text.replace("�", '"')
    return re.sub(r"\n\s*\n+", "\n", text)


def sections(path):
    pages = [clean(p.extract_text()) for p in PdfReader(path).pages]
    full, starts = "", []
    for i, p in enumerate(pages):
        starts.append((len(full), i + 1))
        full += p + "\n"
    page_at = lambda pos: max(pg for off, pg in starts if off <= pos)

    heads, want = [], 1
    for m in HEAD.finditer(full):
        if int(m.group(1)) == want:
            heads.append(m)
            want += 1
    for i, m in enumerate(heads):
        end = heads[i + 1].start() if i + 1 < len(heads) else len(full)
        body = re.sub(r"\s+", " ", full[m.start():end]).strip()
        yield int(m.group(1)), re.sub(r"\s+", " ", m.group(2)).strip(), page_at(m.start()), body


def chunks():
    for act, path in ACTS.items():
        for num, title, page, body in sections(path):
            parts = [body[i:i + MAX_CHARS] for i in range(0, len(body), MAX_CHARS)]
            for j, part in enumerate(parts):
                prefix = "" if j == 0 else f"{act}, Section {num} ({title}), continued: "
                yield f"{act}-{num}-{j}", prefix + part, {"act": act, "section": num, "title": title, "page": page}


if __name__ == "__main__":
    data = list(chunks())
    for act in ACTS:
        secs = sorted({m["section"] for _, _, m in data if m["act"] == act})
        print(f"{act}: {len(secs)} sections, last={secs[-1]}, chunks={sum(m['act'] == act for _, _, m in data)}")
    model = SentenceTransformer(MODEL)
    client = chromadb.PersistentClient(DB_DIR)
    if "laws" in [c.name for c in client.list_collections()]:
        client.delete_collection("laws")
    col = client.create_collection("laws", metadata={"hnsw:space": "cosine"})
    ids, docs, metas = zip(*data)
    col.add(ids=list(ids), documents=list(docs), metadatas=list(metas),
            embeddings=model.encode(list(docs), normalize_embeddings=True).tolist())
    print("stored", col.count(), "chunks")
