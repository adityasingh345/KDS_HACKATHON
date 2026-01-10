
from judge_claims import judge_backstory, aggregate_story_verdict


import csv

def evaluate_training_data(train_data):
    correct = 0
    total = 0
    errors = []

    for sample in train_data:
        print(">>> Evaluating new training sample...")

        book_name = sample["book_name"]
        backstory = sample["content"]
        character = sample.get("char", "").strip()

        label_text = sample["label"].strip().lower()
        if label_text == "consistent":
            true_label = 1
        elif label_text == "contradict":
            true_label = 0
        else:
            raise ValueError(f"Unknown label: {sample['label']}")

        if character:
            backstory = f"{character}. {backstory}"

        print("\n==============================")
        print("Story:", book_name)
        print("Character:", character)

        claim_results = judge_backstory(backstory, book_name)
        predicted_label = aggregate_story_verdict(claim_results)

        print("Predicted:", predicted_label, "True:", true_label)

        if predicted_label == true_label:
            correct += 1
        else:
            errors.append({
                "book_name": book_name,
                "character": character,
                "true": true_label,
                "predicted": predicted_label,
                "claims": claim_results
            })

        total += 1

    accuracy = correct / total if total > 0 else 0
    return accuracy, errors

if __name__ == "__main__": 
    train_path = "data/train.csv" 
    train_data = load_training_data(train_path) 
    train_data = train_data[:5] 
    accuracy, errors = evaluate_training_data(train_data) 
    print("\n===== TRAINING RESULTS =====") 
    print("Accuracy:", accuracy) 
    print("Errors:", len(errors))