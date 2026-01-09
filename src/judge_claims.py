# given a backstory and a book , automatically check wheather the backstory is consistent with the book text 
# claim-level verdicts - SUPPORT / CONTRADICT / NO_evidence
# evidence snippets from novel 
# a final story- level consistency score

# backstory -> claim extraction -> for each claim: -> retrieve relevant book passages (FAISS) -> LLM judges claim vs passage -> aggregate verdicts -> story level verdict
# this is RAG + LLM + RUle based aggregation


import requests
from retrieve_evidence import retrieve_evidence
from extract_claims import extract_claims_from_backstory
from ollama_client import ask_ollama




#we are forcing the LLm into a classifier, not a generator 
def build_judging_prompt(claim: str, evidence: str) -> str:
    return f"""
You are a strict logical evaluator.

CLAIM:
"{claim}"

TEXT:
\"\"\"
{evidence}
\"\"\"

Question:
Does the TEXT logically SUPPORT the claim, CONTRADICT the claim,
or provide NO EVIDENCE?

Rules:
- Answer with exactly one word
- Allowed answers: SUPPORT, CONTRADICT, NO_EVIDENCE
- Do not explain

Answer:
"""

# main thing-> entry point for evaluation
def judge_backstory(backstory_text: str, book_name: str):

    # example back story ->Edmond Dantès grew up poor, distrusts authority, avoids violence, is loyal to his family

    claims = extract_claims_from_backstory(backstory_text)

    all_results = []

    # for each claims we will:- retreieve evidence , judge against multiple chunks aggregate verdict, generate explanation evidence
    for claim in claims:
        print(f"\n Evaluating claim: {claim}")

        judgments = judge_claim_against_chunks(claim, book_name)
        final_verdict = aggregate_claim_verdict(judgments)

        rationale = generate_evidence_rationale(claim, judgments)

        all_results.append({
            "claim": claim,
            "verdict": final_verdict,
            "rationale": rationale
        })

    return all_results

# it retrieves top=k relevant passages judges each passage independently
def judge_claim_against_chunks(
    claim: str,
    book_name: str,
    k: int = 5
):
    # retrieve evidence 
    chunks = retrieve_evidence(claim, book_name, k)

    results = []

    # judge each chunk
    for chunk in chunks:
        prompt = build_judging_prompt(claim, chunk)
        verdict = ask_ollama(prompt).strip().upper()

        results.append({
            "chunk": chunk,
            "verdict": verdict
        })

    return results


# claim level aggregation logic 1. if any chunks contradicts -> CONTRADICT , else if any chunks supports -> SUPPORT, else -> NO_EVIDENCE 
def aggregate_claim_verdict(judgments):
    for j in judgments:
        if j["verdict"] == "CONTRADICT":
            return "CONTRADICT"
    for j in judgments:
        if j["verdict"] == "SUPPORT":
            return "SUPPORT"
    return "NO_EVIDENCE"

# evidence rationale generation turn raw vedrdicts into human-readable justifications
def generate_evidence_rationale(claim, judgments, max_evidence=2):
    rationale = []

    selected = [
        j for j in judgments
        if j["verdict"] in ("CONTRADICT", "SUPPORT")
    ]

    selected = selected[:max_evidence]

    for j in selected:
        if j["verdict"] == "CONTRADICT":
            analysis = (
                "This passage contradicts the claim by showing behavior "
                "that is incompatible with the proposed backstory."
            )
        else:
            analysis = (
                "This passage supports the claim by aligning with the "
                "described behavior in the backstory."
            )

        rationale.append({
            "claim": claim,
            "verdict": j["verdict"],
            "evidence": j["chunk"][:300],
            "analysis": analysis
        })

    return rationale


# story level aggregation 0-> Inconsistent 1 -> consistent  
# if any story contradicts story inconsistent else-> consistent
def aggregate_story_verdict(claim_results):
    """
    claim_results: list of dicts with keys:
        - claim
        - verdict (CONTRADICT / SUPPORT / NO_EVIDENCE)
    Returns:
        0 -> Inconsistent
        1 -> Consistent
    """

    for r in claim_results:
        if r["verdict"] == "CONTRADICT":
            return 0

    return 1


# execution block
if __name__ == "__main__":
    book_name = "The Count of Monte Cristo"

    backstory = """
    Edmond Dantès grew up poor, distrusts authority,
    avoids violence, and is loyal to his family.
    """

    claim_results = judge_backstory(backstory, book_name)

    story_verdict = aggregate_story_verdict(claim_results)

    print("\n===== BACKSTORY EVALUATION =====")
    for r in claim_results:
        print("\nClaim:", r["claim"])
        print("Verdict:", r["verdict"])
        for ev in r["rationale"]:
            print("Evidence:", ev["evidence"][:120])

    print("\n===== FINAL STORY VERDICT =====")
    print("Prediction:", story_verdict)

