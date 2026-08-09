import pandas as pd

PDF_DATASET = "data/pdf_technical_resumes.csv"
CSV_DATASET = "data/csv_technical_resumes_cleaned.csv"

OUTPUT_FILE = "data/technical_resumes_final.csv"


def combine():

    pdf_df = pd.read_csv(PDF_DATASET)
    csv_df = pd.read_csv(CSV_DATASET)

    print("PDF resumes :", len(pdf_df))
    print("CSV resumes :", len(csv_df))

    combined = pd.concat(
        [pdf_df, csv_df],
        ignore_index=True
    )

    combined = combined.drop_duplicates(
        subset=["cleaned_text"]
    )

    combined = combined.reset_index(drop=True)

    combined.to_csv(
        OUTPUT_FILE,
        index=False
    )

    print("\nFinal dataset:", len(combined))
    print("\nCategory distribution:\n")
    print(combined["category"].value_counts())

    print("\nSaved to")
    print(OUTPUT_FILE)


if __name__ == "__main__":
    combine()