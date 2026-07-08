import pandas as pd
import matplotlib.pyplot as plt

TITANIC_URL = "https://raw.githubusercontent.com/datasciencedojo/datasets/master/titanic.csv"


def plot_scatter(x_col="Age", y_col="Fare", csv_url=TITANIC_URL, output_path=None):
    df = pd.read_csv(csv_url)
    df = df.dropna(subset=[x_col, y_col])

    fig, ax = plt.subplots(figsize=(8, 6))
    ax.scatter(df[x_col], df[y_col], s=28, color="#3B82F6", alpha=0.6, edgecolors="none")

    ax.set_xlabel(x_col)
    ax.set_ylabel(y_col)
    ax.set_title(f"{x_col} vs {y_col}")
    ax.grid(True, color="#E5E7EB", linewidth=0.8)
    ax.set_axisbelow(True)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)

    fig.tight_layout()

    if output_path:
        fig.savefig(output_path, dpi=150)
    else:
        plt.show()

    return fig, ax


if __name__ == "__main__":
    plot_scatter(output_path="titanic_scatter.png")
