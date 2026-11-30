# Nepal law RAG — rules for this repo

- This is a personal portfolio demo by Miraj Bhattarai. Describe it honestly: not client work, no fine-tuning.
- Never invent results. Any score in the README must come from a real `python eval.py` run (output in `eval_results.txt`).
- Commit only when Miraj asks. Author: `MirajB1 <mirajbhattarai7@gmail.com>`. No Co-Authored-By / Claude trailers, no mention of Claude in commit messages.
- Never print or commit API keys. `GROQ_API_KEY` lives in the Windows user environment.
- Groq free tier is ~200K tokens/day: a full `eval.py` run costs roughly 100K. Use `python eval.py --retrieval` (no API calls) for chunking / k experiments.
- README must state which version of each Act is used and that answers are not legal advice.
- Windows / PowerShell environment.
