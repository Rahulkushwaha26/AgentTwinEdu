import pandas as pd


def load_data(file_path):
    """Load the raw student dataset."""
    df = pd.read_csv(file_path)
    return df


def clean_data(df):
    """Perform basic data validation and cleaning."""

    # Remove completely empty rows
    df = df.dropna(how="all")

    # Remove duplicate rows
    df = df.drop_duplicates()

    # Check required columns
    required_columns = [
        "Student_ID",
        "Semester",
        "SGPA",
        "CGPA",
        "Future_SGPA",
        "Engagement_Level",
        "High_Risk_Flag",
        "Placement_Status"
    ]

    missing_columns = [
        col for col in required_columns
        if col not in df.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing required columns: {missing_columns}"
        )

    # Convert Student_ID and Semester to integer
    df["Student_ID"] = pd.to_numeric(
        df["Student_ID"], errors="coerce"
    )

    df["Semester"] = pd.to_numeric(
        df["Semester"], errors="coerce"
    )

    # Remove rows where ID or semester is missing
    df = df.dropna(
        subset=["Student_ID", "Semester"]
    )

    df["Student_ID"] = df["Student_ID"].astype(int)
    df["Semester"] = df["Semester"].astype(int)

    # Sort student records chronologically
    df = df.sort_values(
        by=["Student_ID", "Semester"]
    ).reset_index(drop=True)

    return df


if __name__ == "__main__":

    input_path = "data/raw/student_data.csv"

    df = load_data(input_path)
    df = clean_data(df)

    print("Dataset loaded successfully.")
    print(f"Rows: {df.shape[0]}")
    print(f"Columns: {df.shape[1]}")
    print("\nMissing values:")
    print(df.isnull().sum().sum())

    print("\nDuplicate rows:")
    print(df.duplicated().sum())

    print("\nSemester distribution:")
    print(df["Semester"].value_counts().sort_index())