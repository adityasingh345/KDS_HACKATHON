from ollama_client import ask_ollama


def extract_claims_from_backstory(backstory_text: str):
    prompt = f"""
You are given a character backstory.

Task:
- Extract 3–4 HIGH-LEVEL canonical claims.
- Focus on claims that, if false, would contradict the novel’s canon.
- Prefer roles, motivations, timelines, or major life events.
- Avoid minor factual details.
- Each claim must be checkable against the novel text.

Return the claims as a numbered list.

Backstory:
\"\"\"
{backstory_text}
\"\"\"
"""

    response = ask_ollama(prompt)

    claims = []
    for line in response.split("\n"):
        line = line.strip()
        if line and line[0].isdigit():
            claim = line.split(".", 1)[-1].strip()
            claims.append(claim)

    MAX_CLAIMS = 4

    return claims[:MAX_CLAIMS]


if __name__ == "__main__":
    backstory = """
    Edmond Dantès grew up poor, distrusts authority, avoids violence,
    and is deeply loyal to his family.
    """

    claims = extract_claims_from_backstory(backstory)

    print("Extracted claims:")
    for c in claims:
        print("-", c)
