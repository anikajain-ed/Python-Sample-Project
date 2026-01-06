import pandas as pd
import matplotlib.pyplot as plt


def load_fitness_data(filepath):
    df = pd.read_csv(filepath)

    df["activity_date"] = pd.to_datetime(
        df["activity_date"],
        dayfirst=True,
        format="mixed"
    )

    df["goal_met"] = (
        df["goal_met"]
        .astype(str)
        .str.strip()
        .str.upper()
        .map({"TRUE": True, "FALSE": False})
    )

    return df


def explore_data(df):
    print("Dataset Shape:", df.shape)
    print("\nColumn Types:\n", df.dtypes)
    print("\nMissing Values:\n", df.isnull().sum())
    print("\nSummary Statistics:\n", df.describe())

    print("\nAnomalies")
    print("Zero steps:", (df["steps"] == 0).sum())
    print("High activity time:", (df["active_minutes"] > 200).sum())
    print("High calorie burn:", (df["calories_burned"] > 1000).sum())


def categorize_age_decade(age):
    return f"{(age // 10) * 10}s"


def analyze_goal_achievement(df):
    summary = (
        df.groupby("age_group")
        .agg(
            goals_met=("goal_met", "sum"),
            total=("goal_met", "count"),
            success_rate=("goal_met", "mean"),
            avg_minutes=("active_minutes", "mean"),
        )
        .round(2)
    )

    summary["success_rate"] = (summary["success_rate"] * 100).round(1)
    return summary.sort_index()


def plot_results(df):
    grouped = df.groupby("age_group")

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))

    axes[0].bar(
        grouped["goal_met"].mean().index,
        grouped["goal_met"].mean().values * 100,
    )
    axes[0].set_title("Goal Success by Age Group")
    axes[0].set_ylabel("Success Rate (%)")
    axes[0].grid(axis="y", alpha=0.3)

    axes[1].bar(
        grouped["active_minutes"].mean().index,
        grouped["active_minutes"].mean().values,
    )
    axes[1].set_title("Average Active Minutes by Age Group")
    axes[1].set_ylabel("Minutes per Day")
    axes[1].grid(axis="y", alpha=0.3)

    plt.tight_layout()
    plt.show()


def main():
    df = load_fitness_data("/content/fitness_data_diverse.csv")

    df["age_group"] = df["age"].apply(categorize_age_decade)

    explore_data(df)

    results = analyze_goal_achievement(df)
    print("\nGoal Achievement Summary\n", results)

    plot_results(df)

    best = results["success_rate"].idxmax()
    most_active = results["avg_minutes"].idxmax()

    print("\nInsights")
    print(f"Highest goal success: {best}")
    print(f"Most active group: {most_active}")


if __name__ == "__main__":
    main()
