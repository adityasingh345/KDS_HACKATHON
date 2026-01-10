📚 Backstory Consistency Verification
Kharagpur Data Science Hackathon 2026 — Track A

This repository contains our submission for the Kharagpur Data Science Hackathon 2026 (Track A).
The project focuses on verifying whether a given character backstory is consistent or contradictory with the canonical events of long-form literary narratives.

The system uses a retrieval-augmented, claim-level reasoning pipeline to evaluate backstories against two classic novels:

The Count of Monte Cristo — Alexandre Dumas

In Search of the Castaways — Jules Verne

🚀 Problem Overview

Given:

A full novel text

A hypothetical character backstory

The task is to determine whether the backstory:

CONSISTENT — aligns with the novel

CONTRADICT — conflicts with the novel at any point

A single contradiction is sufficient to invalidate the entire backstory.

🧠 Approach Summary

The system follows a modular and interpretable pipeline:

Backstory
 → Claim Extraction
 → Evidence Retrieval (FAISS)
 → Claim-Level Judgment (LLM)
 → Verdict Aggregation
 → Final Prediction

Key Ideas

Decompose backstories into atomic factual claims

Retrieve relevant passages from the novel using embeddings

Judge each claim independently

Aggregate results using strict logical rules

This design prioritizes reasoning quality, transparency, and reproducibility.

🗂 Project Structure
.
├── data/
│   ├── novels/
│   │   ├── The_Count_of_Monte_Cristo.txt
│   │   └── In_Search_of_the_Castaways.txt
│   ├── train.csv
│   └── test.csv
│
├── src/
│   ├── chunk_novel.py              # Chunk long novels
│   ├── build_index.py              # Build FAISS indices
│   ├── retrieve_evidence.py        # Retrieve relevant chunks
│   ├── extract_claims.py           # Extract atomic claims
│   ├── judge_claims.py             # Claim-level judgment
│   ├── evaluate_train.py           # Training evaluation (subset)
│   └── generate_test_prediction.py # Generate test predictions
│
├── results.csv                     # Final predictions
├── requirements.txt
└── README.md

⚙️ Environment & Dependencies

Python: ≥ 3.10

Embedding Model: all-MiniLM-L6-v2 (SentenceTransformers)

Vector Store: FAISS

LLM Inference: Ollama (local)

Model Used: llama3.1

Install dependencies:

pip install -r requirements.txt

🖥 Local LLM Setup (Ollama)

This project uses local LLM inference for full reproducibility.

Install Ollama:
https://ollama.com

Pull the model:

ollama pull llama3.1


Start the server:

ollama serve


Ollama runs at:

http://localhost:11434

▶️ How to Run the Project
1️⃣ Build FAISS indices
python src/build_index.py


This step embeds and indexes the novels for retrieval.

2️⃣ (Optional) Evaluate on training data
python src/evaluate_train.py


⚠️ Note: Due to local CPU constraints, evaluation is performed on small subsets of the training data.

3️⃣ Generate test predictions
python src/generate_test_prediction.py


This produces:

results.csv


with the required format:

id,label


(or id,label,rationale if rationale generation is enabled).

📄 Output Format
results.csv

Each row corresponds to a test example:

id,label
46,consistent
137,contradict


Labels:

consistent

contradict

🧪 Notes on Rationale Generation

The system supports evidence-based rationales at the claim level.
However, due to local execution constraints and runtime considerations, rationale generation is treated as optional and not required for final predictions.

All submitted predictions are generated directly by the code, without manual modification.

⚠️ Limitations (Honest Disclosure)

CPU-based local inference is slow

Claim extraction depends on LLM behavior

Full training-set evaluation is computationally expensive

Implicit or metaphorical contradictions are harder to detect

These limitations are openly acknowledged in line with the hackathon’s emphasis on transparency and reasoning clarity.

📌 Reproducibility Statement

All results in results.csv can be reproduced by:

Installing the listed dependencies

Running the provided scripts

Using the same local Ollama setup

No proprietary APIs or hidden resources are used.

🏁 Final Notes

This project prioritizes:

Interpretability

Grounded reasoning

Honest reporting of constraints

It is designed to reflect realistic system behavior under limited computational resources, in accordance with the hackathon guidelines.

🙌 Acknowledgements

Thanks to the Kharagpur Data Science Hackathon 2026 organizers for designing a challenging and reasoning-focused task.
