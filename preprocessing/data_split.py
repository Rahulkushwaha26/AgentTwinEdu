import pandas as pd
from sklearn.model_selection import train_test_split
from preprocessing.feature_engineering import create_features
from preprocessing.data_cleaning import clean_data

def split_by_student(df, test_size=0.20, random_state=42):
    """
    Split data at student level.

    All semester records of one student remain
    in the same train or test set.
    """

    student_ids = df["Student_ID"].unique()

    train_students, test_students = train_test_split(
        student_ids,
        test_size=test_size,
        random_state=random_state
    )

    train_df = df[
        df["Student_ID"].isin(train_students)
    ].copy()

    test_df = df[
        df["Student_ID"].isin(test_students)
    ].copy()

    train_df = train_df.sort_values(
        ["Student_ID", "Semester"]
    ).reset_index(drop=True)

    test_df = test_df.sort_values(
        ["Student_ID", "Semester"]
    ).reset_index(drop=True)

    return train_df, test_df


if __name__ == "__main__":

    input_path = "data/raw/student_data.csv"
    output_train = "data/processed/train.csv"
    output_test = "data/processed/test.csv"

    # 1. Load raw data
    df = pd.read_csv(input_path)

    print(f"Raw dataset: {df.shape}")

    # 2. Clean data
    df = clean_data(df)

    print(f"After cleaning: {df.shape}")

    # 3. Feature engineering
    df = create_features(df)

    print(f"After feature engineering: {df.shape}")

    # 4. Student-level split
    train_df, test_df = split_by_student(df)

    # 5. Save processed datasets
    train_df.to_csv(output_train, index=False)
    test_df.to_csv(output_test, index=False)

    # 6. Display results
    print("\nStudent-level split completed.")

    print("\nTrain:")
    print(f"Rows: {len(train_df)}")
    print(f"Students: {train_df['Student_ID'].nunique()}")

    print("\nTest:")
    print(f"Rows: {len(test_df)}")
    print(f"Students: {test_df['Student_ID'].nunique()}")

    # 7. Verify student leakage
    overlap = set(
        train_df["Student_ID"]
    ).intersection(
        set(test_df["Student_ID"])
    )

    print(f"\nStudent overlap: {len(overlap)}")

    if len(overlap) == 0:
        print("SUCCESS: No student data leakage.")
    else:
        print("WARNING: Student leakage detected!")

    # 8. Verify new features
    new_features = [
        "Academic_Average",
        "Technical_Skill_Average",
        "Placement_Skill_Average",
        "Learning_Activity",
        "Total_Backlog_Burden"
    ]

    print("\nNew features present:")
    for feature in new_features:
        print(f"{feature}: {feature in train_df.columns}")