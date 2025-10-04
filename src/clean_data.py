import pandas as pd
import os

def clean_dataset(input_path, output_path):
    # Load, skip comments
    df = pd.read_csv(input_path, comment="#", engine="python")

    # Drop error columns (_err1, _err2)
    drop_cols = [c for c in df.columns if "_err1" in c or "_err2" in c]
    df = df.drop(columns=drop_cols, errors="ignore")

    # Drop ID-like cols
    drop_id_cols = ["kepid", "kepoi_name", "kepler_name"]
    df = df.drop(columns=[c for c in drop_id_cols if c in df.columns])

    # Encode categorical columns
    cat_cols = df.select_dtypes(include=["object"]).columns
    for col in cat_cols:
        df[col] = df[col].astype("category").cat.codes

    # Fill missing numeric with median
    num_cols = df.select_dtypes(include=["float64", "int64"]).columns
    df[num_cols] = df[num_cols].apply(lambda x: x.fillna(x.median()))

    # Save cleaned
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    df.to_csv(output_path, index=False)

    print(f"✅ Cleaned data saved at {output_path}")
    print("Shape:", df.shape)

if __name__ == "__main__":
    input_file = "../data/data_1.csv"
    output_file = "../cleaned_data/data_1_cleaned.csv"
    clean_dataset(input_file, output_file)
