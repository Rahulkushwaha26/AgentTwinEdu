import pandas as pd
def create_features(df):
    """Created new features based on existing columns."""
    df = df.copy()

    # Academic performance indicator
    df["Academic_Average"] = (
        df["Internal_Marks"]
        + df["Lab_Marks"]
        + df["Assessment_Score"]
        + df["Assignment_Score"]
    ) / 4

    # Technical skill indicator
    df["Technical_Skill_Average"] = (
        df["Coding_Score"]
        + df["DSA_Score"]
        + df["Aptitude_Score"]
    ) / 3

    # Overall placement skill indicator
    df["Placement_Skill_Average"] = (
        df["Coding_Score"]
        + df["DSA_Score"]
        + df["Aptitude_Score"]
        + df["Communication_Score"]
    ) / 4

    # Learning activity indicator
    df["Learning_Activity"] = (
        df["LMS_Logins"]
        + df["Resource_Views"]
        + df["Quiz_Attempts"]
        + df["Forum_Posts"]
    )

    # Backlog burden
    df["Total_Backlog_Burden"] = (
        df["Previous_Backlogs"]
        + df["Current_Backlogs"]
        + df["Failed_Subjects"]
    )

    return df


if __name__ == "__main__":

    input_path = "data/raw/student_data.csv"

    df = pd.read_csv(input_path)

    df = create_features(df)

    print("Feature engineering completed.")

    print("\nDataset shape:")
    print(df.shape)

    print("\nNew features:")
    print([
        "Academic_Average",
        "Technical_Skill_Average",
        "Placement_Skill_Average",
        "Learning_Activity",
        "Total_Backlog_Burden"
    ])