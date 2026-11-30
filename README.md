# Nepal Labour & Consumer Law Q&A (RAG demo)

A personal portfolio project: a retrieval-augmented question-answering bot over two Nepali laws.
It is a demo, not client work, and no model is fine-tuned. **Answers are not legal advice.**

## Which versions of the Acts

| Act | Source | Version |
|---|---|---|
| Labour Act, 2017 (2074) | English translation by the Nepal Law Commission, via FAOLEX ([NEP225978.pdf](https://faolex.fao.org/docs/pdf/NEP225978.pdf)) | **Original 2017 text** as authenticated 4 Sept 2017. The Act was later amended (2018); those amendments are **not** reflected. |
| Consumer Protection Act, 2075 (2018) | English translation, ADB law library | Original 2018 text as authenticated 18 Sept 2018. |

These are unofficial English translations. The Nepali text is authoritative.

## How it works

1. **Extract** (`ingest.py`): pypdf pulls text, then the script strips the `www.lawcommission.gov.np` header and page-number lines.
2. **Chunk by section**: a regex finds headings like `45. Maternity leave:`. A match only counts if its number is the next expected section, so wrapped lines that happen to start with a number are ignored. Result: Labour Act 183 sections and Consumer Protection Act 65 sections (both match the Acts' actual last section). Sections longer than 2,500 characters are split into parts that keep the section label. 261 chunks in total, each with metadata `{act, section, title, page}`.
3. **Embed**: `BAAI/bge-small-en-v1.5` (a small, free, local sentence-transformers model). The vectors go into a persistent Chroma DB that uses cosine distance.
4. **Answer** (`rag.py`): the question is embedded, the top k=4 sections are retrieved, and they go to Groq `openai/gpt-oss-120b` (temperature 0) with instructions to use only those excerpts, cite (Act, Section N), and reply "Not covered in these Acts." otherwise.

## Run it (PowerShell)

```powershell
pip install -r requirements.txt
```
```powershell
python ingest.py
```
```powershell
python rag.py
```
```powershell
streamlit run app.py
```

`GROQ_API_KEY` is read from the environment. If it isn't there, the script falls back to the Windows user environment variable.

## Evaluation (`eval.py`)

There are 32 fixed questions. I wrote each one by reading the Act text and recorded its expected act + section, plus key phrases the answer must contain. There are also 5 out-of-scope questions (tax, company registration, criminal code, passports, traffic).

- **Retrieval hit rate**: is the expected section among the top-k chunks? This step runs locally and costs nothing.
- **Answer correctness**: does the answer contain an expected key phrase **and** cite the expected section number? This is a string rule, not an LLM judge.

Results from a real run (30 Nov 2026, full output in `eval_results.txt`):

| Metric | Result |
|---|---|
| Retrieval hit@1 | 31/32 (97%) |
| Retrieval hit@2 / @4 / @6 / @8 | 32/32 (100%) |
| Answer correct (strict grader, as run) | 27/32 (84%) |
| Answer correct (same answers, re-graded after fixing the grader) | 32/32 |
| Out-of-scope questions refused | 5/5 |

On the 27 → 32 change: none of the 5 "failures" were wrong answers. The grader was too literal. The model writes Unicode non-breaking hyphens (`fifty‑eight`), `10 %` and `half‑hour`, and plain substring matching missed them. I read all 5 answers myself and each was correct and cited the right section. The grader now normalises those characters, and I re-scored the saved answers with it. I did not re-run the full eval (it costs about 100K of the ~200K daily free Groq tokens), so the next `python eval.py` run will confirm the score.

Because retrieval was already 100% at k=2, I kept k=4. No chunking or k tuning was needed, so there are no before/after numbers.

## Limits (read these before trusting the scores)

- **The eval is small and easy.** I wrote all 32 questions myself after reading the text, so they reuse the Acts' own wording ("maternity leave", "gratuity"). That favours retrieval. Real users' paraphrased or multi-section questions will score lower.
- The string-match grader can't judge partially correct or overlong answers. Treat it as a smoke test, not a benchmark.
- 5 out-of-scope questions is a very small sample. All of them were far off-topic. Near-miss questions (e.g. something the 2018 amendment changed) haven't been tested.
- The Labour Act text is the unamended 2017 version (see above).
- PDF extraction leaves some split words in titles (e.g. "Additional r emuneration"). Retrieval still worked, but the citations look a little rough.
- Each question is answered on its own. There's no conversation memory.
