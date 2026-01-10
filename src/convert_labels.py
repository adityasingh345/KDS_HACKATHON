import csv

input_file = "results.csv"
output_file = "results_converted.csv"

with open(input_file, newline="", encoding="utf-8") as infile, \
     open(output_file, "w", newline="", encoding="utf-8") as outfile:

    reader = csv.DictReader(infile)
    writer = csv.writer(outfile)

    writer.writerow(["id", "prediction"])

    for row in reader:
        label = row["label"].strip().lower()
        prediction = "1" if label == "consistent" else "0"
        writer.writerow([row["id"], prediction])

print(" Converted file saved as results_converted.csv")
