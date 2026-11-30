"""Fixed eval set. Retrieval hit rate is free (local); answer correctness calls Groq.

python eval.py               -> retrieval sweep over k, then full answer eval at rag.K
python eval.py --retrieval   -> retrieval sweep only (no API calls)

Answer correctness is a simple rule, not an LLM judge: the answer must contain one of the
expected key phrases AND cite the expected section number. Out-of-scope questions pass
if the answer says "not covered".
"""
import re
import sys

L, C = "Labour Act 2017", "Consumer Protection Act 2018"
# (question, act, section, key phrases — any one must appear in the answer)
QA = [
    ("How long can a probation period be under the Labour Act?", L, 13, ["six months", "6 months"]),
    ("What are the maximum normal working hours per day and per week?", L, 28, ["eight hours", "8 hours", "48"]),
    ("How much rest must a worker get after five hours of continuous work?", L, 28, ["half an hour", "half-hour", "30 minutes"]),
    ("What is the maximum overtime a worker can be made to work in a week?", L, 30, ["twenty-four", "twenty - four", "24"]),
    ("How much festival allowance is a worker entitled to each year?", L, 37, ["one month", "1 month"]),
    ("How is home leave earned?", L, 43, ["twenty days", "20 days"]),
    ("How many days of paid sick leave does a worker get per year?", L, 44, ["twelve", "12"]),
    ("When does a worker need a doctor's certificate for sick leave?", L, 44, ["three", "3"]),
    ("How many weeks of maternity leave does a female worker get?", L, 45, ["fourteen weeks", "14 weeks"]),
    ("How many days of mourning leave is a worker entitled to?", L, 48, ["thirteen", "13"]),
    ("What percentage of basic pay is deducted for the provident fund?", L, 52, ["ten percent", "10%", "10 percent"]),
    ("How much does the employer deposit each month for gratuity?", L, 53, ["8.33"]),
    ("What is the minimum medical insurance an employer must buy for each worker?", L, 54, ["one hundred thousand", "100,000", "1,00,000"]),
    ("What is the minimum accident insurance coverage per worker and who pays the premium?", L, 55, ["seven hundred thousand", "700,000", "7,00,000"]),
    ("At what age does compulsory retirement happen for regular employees?", L, 147, ["fifty-eight", "58"]),
    ("How often is the minimum wage fixed?", L, 106, ["two years", "2 years"]),
    ("Does a foreign national need a work permit to work in Nepal?", L, 23, ["work permit"]),
    ("What can an employer do to a worker who commits sexual harassment at work?", L, 132, ["dismiss"]),
    ("How much notice must be given before terminating employment of four weeks to one year?", L, 144, ["seven days", "7 days"]),
    ("Can an employer retrench workers when the business faces financial problems?", L, 145, ["retrench"]),
    ("What types of employment does the Labour Act allow?", L, 10, ["casual", "part-time", "time-based"]),
    ("What rights does a consumer have under the Consumer Protection Act?", C, 3, ["quality"]),
    ("What information must be shown on a product label?", C, 6, ["batch", "retail price", "date of manufacture"]),
    ("Within how many days can a dissatisfied buyer return goods to the seller?", C, 14, ["seven days", "7 days"]),
    ("Who must keep a bill or invoice for goods bought for sale?", C, 15, ["importer", "seller"]),
    ("What counts as an unfair trade and business activity?", C, 16, ["mislead", "conceal"]),
    ("Do shops have to display a price list?", C, 20, ["price list"]),
    ("How can someone make a complaint about a seller acting against consumer interest?", C, 36, ["writing", "oral", "electronic"]),
    ("Can an Inspection Officer impose a fine on the spot during market monitoring?", C, 39, ["fine"]),
    ("Within how many days can a Consumer Court decision be appealed and to which court?", C, 45, ["thirty days", "30 days"]),
    ("How much reward does an informant get for reporting a consumer offence?", C, 56, ["ten percent", "10%", "one million", "10 percent"]),
    ("Who can claim compensation if a defective product causes harm?", C, 50, ["consumer association", "heir"]),
]
OUT_OF_SCOPE = [
    "What is the income tax rate for individuals in Nepal?",
    "How do I register a private limited company in Nepal?",
    "What is the punishment for theft under the Muluki Criminal Code?",
    "What are the requirements to get a Nepali passport?",
    "What is the speed limit on highways in Nepal?",
]


def norm(s):
    # model output uses non-breaking hyphens/spaces ("fifty‑eight", "10 %"); the first run's
    # grader missed 5 correct answers because of this
    s = re.sub(r"[‐-―]", "-", s.lower())
    s = re.sub(r"[   ]", " ", s)
    return re.sub(r"\s*-\s*", "-", s).replace(" %", "%").replace("*", "")


assert norm("**fifty‑eight**") == "fifty-eight" and norm("twenty - four") == norm("twenty-four") and "10%" in norm("10 % of")


def retrieval_sweep(ks=(1, 2, 4, 6, 8)):
    import rag
    ranks = []
    for q, act, sec, _ in QA:
        hits = rag.retrieve(q, max(ks))
        pos = [i for i, h in enumerate(hits) if h["act"] == act and h["section"] == sec]
        ranks.append(pos[0] if pos else None)
    for k in ks:
        n = sum(r is not None and r < k for r in ranks)
        print(f"retrieval hit@{k}: {n}/{len(QA)} = {n / len(QA):.0%}")
    return ranks


def answer_eval():
    import rag
    ok, rows = 0, []
    for q, act, sec, keys in QA:
        a, hits = rag.ask(q)
        has_key = any(norm(k) in norm(a) for k in keys)
        cites = re.search(rf"Section\s*{sec}\b", a) is not None
        hit = any(h["act"] == act and h["section"] == sec for h in hits)
        ok += has_key and cites
        rows.append((has_key and cites, hit, q, a))
    oos = 0
    for q in OUT_OF_SCOPE:
        a, _ = rag.ask(q)
        good = "not covered" in a.lower()
        oos += good
        rows.append((good, None, q, a))
    for good, hit, q, a in rows:
        print(f"\n[{'PASS' if good else 'FAIL'}] retrieved={hit} {q}\n  {a}")
    print(f"\nanswer correct (key fact + right section cited): {ok}/{len(QA)} = {ok / len(QA):.0%}")
    print(f"out-of-scope correctly refused: {oos}/{len(OUT_OF_SCOPE)}")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    retrieval_sweep()
    if "--retrieval" not in sys.argv:
        answer_eval()
