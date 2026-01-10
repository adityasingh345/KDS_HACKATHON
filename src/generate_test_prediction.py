import csv
from judge_claims import judge_backstory, aggregate_story_verdict


TEST_PATH = "data/test.csv"
OUTPUT_PATH = "results.csv"


def load_test_data(path):
    samples = []
    with open(path, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            samples.append(row)
    return samples


def generate_predictions(test_data):
    results = []

    for i, sample in enumerate(test_data):
        book_name = sample["book_name"]
        backstory = sample["content"]
        character = sample.get("char", "").strip()
        sample_id = sample.get("id")

        if character:
            backstory = f"{character}. {backstory}"

        print("\n==============================")
        print(f"Sample {i+1}")
        print("Book:", book_name)
        print("Character:", character)

        claim_results = judge_backstory(backstory, book_name)
        predicted_label = aggregate_story_verdict(claim_results)

        # Map numeric prediction → string label
        if predicted_label == 1:
            label = "consistent"
        else:
            label = "contradict"

        results.append({
            "id": sample_id,
            "label": label
        })

    return results


def write_results(results, path):
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["id", "label"])
        writer.writeheader()
        for r in results:
            writer.writerow(r)


if __name__ == "__main__":
    print(">>> Generating test predictions")

    test_data = load_test_data(TEST_PATH)

    # OPTIONAL: start with 2 samples to sanity-check
    # test_data = test_data[:2]

    predictions = generate_predictions(test_data)
    write_results(predictions, OUTPUT_PATH)

    print("\n DONE: results.csv generated")
