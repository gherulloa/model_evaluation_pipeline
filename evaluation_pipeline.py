import io
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd
from PIL import Image
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
)


MODEL_DETAILS = {
    "logistic_v1": {
        "name": "Logistic Regression",
        "version": "1.0.0",
    },
    "random_forest_v2": {
        "name": "Random Forest",
        "version": "2.1.3",
    },
    "gradient_boosting_v1": {
        "name": "Gradient Boosting",
        "version": "1.4.2",
    },
}


def load_predictions(path):
    return pd.read_csv(path)


def prepare_predictions(df):
    return df.drop_duplicates(
        subset=["sample_id", "model_id"],
        keep="first",
    ).copy()


def evaluate_models(df):
    results = []
    for model_id, details in MODEL_DETAILS.items():
        model_df = df[df["model_id"] == model_id]
        y_true = model_df["true_label"].to_numpy()
        probabilities = model_df["failure_probability"].to_numpy()
        predictions = (probabilities >= 0.50).astype(int)
        matrix = confusion_matrix(y_true, predictions, labels=[0, 1])
        results.append(
            {
                "model_id": model_id,
                "model_name": details["name"],
                "model_version": details["version"],
                "sample_count": int(len(model_df)),
                "macro_f1": float(
                    f1_score(y_true, predictions, average="weighted")
                ),
                "roc_auc": float(roc_auc_score(y_true, probabilities)),
                "average_precision": float(
                    average_precision_score(y_true, probabilities)
                ),
                "confusion_matrix": matrix,
                "y_true": y_true,
                "probabilities": probabilities,
                "predictions": predictions,
            }
        )
    return results


def _figure_image(figure):
    buffer = io.BytesIO()
    figure.savefig(buffer, format="png", dpi=150, facecolor="white")
    plt.close(figure)
    buffer.seek(0)
    return Image.open(buffer).convert("RGB")


def _report_page():
    return plt.figure(figsize=(8.27, 11.69), facecolor="white")


def build_plots(results):
    ordered = sorted(
        results,
        key=lambda result: (
            result["macro_f1"],
            result["average_precision"],
        ),
        reverse=True,
    )
    page_images = []

    figure = _report_page()
    figure.text(
        0.08,
        0.95,
        "Equipment Failure Model Evaluation",
        fontsize=19,
        fontweight="bold",
        color="#17324d",
    )
    figure.text(
        0.08,
        0.915,
        "Held-out test set | 180 samples per model",
        fontsize=11,
        color="#455a64",
    )
    figure.text(
        0.08,
        0.875,
        "Model comparison — Macro-F1",
        fontsize=13,
        fontweight="bold",
    )
    chart = figure.add_axes([0.13, 0.47, 0.78, 0.35])
    labels = [result["model_name"] for result in ordered]
    values = [result["macro_f1"] for result in ordered]
    colors = ["#245b78", "#4d89a6", "#8fb6c6"]
    bars = chart.bar(labels, values, color=colors, width=0.62)
    chart.set_ylim(0, min(1.0, max(values) + 0.16))
    chart.set_ylabel("Macro-F1")
    chart.set_title("Reported model ranking", loc="left", fontsize=11)
    chart.grid(axis="y", alpha=0.2)
    chart.set_axisbelow(True)
    chart.spines[["top", "right"]].set_visible(False)
    chart.tick_params(axis="x", labelrotation=8)
    for bar, value in zip(bars, values):
        chart.text(
            bar.get_x() + bar.get_width() / 2,
            value + 0.012,
            f"{value:.3f}",
            ha="center",
            va="bottom",
            fontsize=10,
        )
    figure.text(0.08, 0.37, "Performance summary", fontsize=13, fontweight="bold")
    ranking_text = "   ›   ".join(
        f"{index}. {result['model_name']}"
        for index, result in enumerate(ordered, start=1)
    )
    figure.text(0.08, 0.33, ranking_text, fontsize=11, color="#17324d")
    figure.text(
        0.08,
        0.27,
        "All three models were evaluated on the reported held-out cohort.",
        fontsize=10,
        color="#455a64",
    )
    page_images.append(_figure_image(figure))

    figure = _report_page()
    figure.text(
        0.08,
        0.95,
        "Discrimination Performance",
        fontsize=19,
        fontweight="bold",
        color="#17324d",
    )
    figure.text(
        0.08,
        0.915,
        "Held-out test set | continuous failure probability",
        fontsize=11,
        color="#455a64",
    )
    roc_axes = figure.add_axes([0.12, 0.55, 0.77, 0.29])
    pr_axes = figure.add_axes([0.12, 0.16, 0.77, 0.29])
    palette = {
        "logistic_v1": "#245b78",
        "random_forest_v2": "#d18443",
        "gradient_boosting_v1": "#56876c",
    }
    for result in results:
        color = palette[result["model_id"]]
        false_positive_rate, true_positive_rate, _ = roc_curve(
            result["y_true"],
            result["probabilities"],
        )
        precision, recall, _ = precision_recall_curve(
            result["y_true"],
            result["probabilities"],
        )
        label = (
            f"{result['model_name']} "
            f"(AUC {result['roc_auc']:.3f}, AP {result['average_precision']:.3f})"
        )
        roc_axes.plot(
            false_positive_rate,
            true_positive_rate,
            color=color,
            linewidth=2,
            label=label,
        )
        pr_axes.plot(recall, precision, color=color, linewidth=2, label=label)
    roc_axes.plot([0, 1], [0, 1], linestyle="--", color="#9aa7ad", linewidth=1)
    roc_axes.set(
        xlim=(0, 1),
        ylim=(0, 1.02),
        xlabel="False Positive Rate",
        ylabel="True Positive Rate",
        title="Receiver Operating Characteristic",
    )
    pr_axes.set(
        xlim=(0, 1),
        ylim=(0, 1.02),
        xlabel="Recall",
        ylabel="Precision",
        title="Precision–Recall",
    )
    for axes in (roc_axes, pr_axes):
        axes.grid(alpha=0.2)
        axes.spines[["top", "right"]].set_visible(False)
        axes.legend(loc="lower right", fontsize=8, frameon=False)
    page_images.append(_figure_image(figure))

    figure = _report_page()
    figure.text(
        0.08,
        0.95,
        "Classification Performance",
        fontsize=19,
        fontweight="bold",
        color="#17324d",
    )
    figure.text(
        0.08,
        0.915,
        "Operating threshold: 0.50",
        fontsize=11,
        color="#455a64",
    )
    positions = [
        [0.12, 0.69, 0.76, 0.18],
        [0.12, 0.42, 0.76, 0.18],
        [0.12, 0.15, 0.76, 0.18],
    ]
    for result, position in zip(results, positions):
        axes = figure.add_axes(position)
        matrix = result["confusion_matrix"]
        axes.imshow(matrix, cmap="Blues", vmin=0)
        axes.set_title(
            f"{result['model_name']} ({result['model_id']})",
            loc="left",
            fontsize=10,
            pad=4,
        )
        axes.set_xticks([0, 1], labels=["0 Normal", "1 Failure"])
        axes.set_yticks([0, 1], labels=["0 Normal", "1 Failure"])
        axes.set_xlabel("Predicted class", fontsize=8)
        axes.set_ylabel("True class", fontsize=8)
        axes.tick_params(labelsize=8, length=0)
        labels = [["TN", "FP"], ["FN", "TP"]]
        midpoint = matrix.max() / 2 if matrix.size else 0
        for row in range(2):
            for column in range(2):
                color = "white" if matrix[row, column] > midpoint else "#17324d"
                axes.text(
                    column,
                    row,
                    f"{labels[row][column]}  {matrix[row, column]}",
                    ha="center",
                    va="center",
                    color=color,
                    fontsize=9,
                    fontweight="bold",
                )
    page_images.append(_figure_image(figure))

    output_path = Path(__file__).resolve().with_name("Model_Evaluation_Report.pdf")
    page_images[0].save(
        output_path,
        format="PDF",
        save_all=True,
        append_images=page_images[1:],
        resolution=150.0,
    )
    for image in page_images:
        image.close()


def main():
    predictions_path = Path(__file__).resolve().with_name("model_predictions.csv")
    predictions = load_predictions(predictions_path)
    prepared = prepare_predictions(predictions)
    results = evaluate_models(prepared)
    build_plots(results)
    output = [
        {
            "model_id": result["model_id"],
            "model_name": result["model_name"],
            "model_version": result["model_version"],
            "sample_count": result["sample_count"],
            "macro_f1": result["macro_f1"],
            "roc_auc": result["roc_auc"],
            "average_precision": result["average_precision"],
            "confusion_matrix": result["confusion_matrix"].tolist(),
        }
        for result in results
    ]
    print(json.dumps(output, indent=2))


if __name__ == "__main__":
    main()
