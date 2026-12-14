"""Week 02 independent practical task: Study-time Statistics."""

from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

STUDY_HOURS = np.array([1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 5.0], dtype=float)
QUIZ_MARKS = np.array([42, 48, 55, 62, 68, 74, 81, 88], dtype=float)
OUTPUT_DIR = Path(__file__).parent / "outputs"


def safe_correlation(x, y):
    """Return Pearson correlation, or None when either vector is constant."""
    if np.std(x) == 0 or np.std(y) == 0:
        return None
    return float(np.corrcoef(x, y)[0, 1])


def descriptive_statistics(values):
    return {
        "mean": float(np.mean(values)),
        "median": float(np.median(values)),
        "population_variance": float(np.var(values, ddof=0)),
        "sample_variance": float(np.var(values, ddof=1)),
        "population_std_dev": float(np.std(values, ddof=0)),
        "sample_std_dev": float(np.std(values, ddof=1)),
    }


def gradient_descent(x, y, learning_rate, iterations=1000):
    """Fit y_hat = w*x+b using batch gradient descent and MSE."""
    w, b = 0.0, 0.0
    n = len(x)
    losses = []

    for _ in range(iterations):
        predictions = w * x + b
        errors = predictions - y
        loss = float(np.mean(errors ** 2))
        losses.append(loss)

        dw = (2 / n) * np.sum(errors * x)
        db = (2 / n) * np.sum(errors)
        w -= learning_rate * dw
        b -= learning_rate * db

        if not np.isfinite(w) or not np.isfinite(b):
            break

    # Record loss after the final parameter update for a fair final comparison.
    final_loss = float(np.mean((w * x + b - y) ** 2))
    return w, b, losses, final_loss


def fmt(value):
    return "undefined (constant vector has zero standard deviation)" if value is None else f"{value:.6f}"


def main():
    OUTPUT_DIR.mkdir(exist_ok=True)

    study_stats = descriptive_statistics(STUDY_HOURS)
    marks_stats = descriptive_statistics(QUIZ_MARKS)
    dot = float(np.dot(STUDY_HOURS, QUIZ_MARKS))
    covariance = float(np.cov(STUDY_HOURS, QUIZ_MARKS, ddof=0)[0, 1])
    correlation = safe_correlation(STUDY_HOURS, QUIZ_MARKS)

    # Outlier experiment: replace 5 study hours with 25.
    outlier_hours = STUDY_HOURS.copy()
    outlier_hours[-1] = 25.0
    outlier_stats = descriptive_statistics(outlier_hours)

    # Constant-vector edge case.
    constant_hours = np.full(8, 5.0)
    constant_std = float(np.std(constant_hours))
    constant_corr = safe_correlation(constant_hours, QUIZ_MARKS)

    # Standardize x and y for numerically stable gradient descent.
    x_mean, x_std = np.mean(STUDY_HOURS), np.std(STUDY_HOURS)
    y_mean, y_std = np.mean(QUIZ_MARKS), np.std(QUIZ_MARKS)
    x_scaled = (STUDY_HOURS - x_mean) / x_std
    y_scaled = (QUIZ_MARKS - y_mean) / y_std

    runs = {}
    for rate in (0.01, 0.1):
        runs[rate] = gradient_descent(x_scaled, y_scaled, rate, iterations=1000)

    lines = [
        "WEEK 02 – STUDY-TIME STATISTICS",
        "=" * 42,
        f"Study hours: {STUDY_HOURS.tolist()}",
        f"Quiz marks:  {QUIZ_MARKS.tolist()}",
        "",
        "1. Descriptive statistics",
    ]
    for label, stats in (("Study hours", study_stats), ("Quiz marks", marks_stats)):
        lines.append(f"{label}:")
        for key, value in stats.items():
            lines.append(f"  {key.replace('_', ' ')}: {value:.6f}")

    lines += [
        "",
        "2. Vector operations and paired observations",
        f"Dot product: {dot:.6f}",
        f"Population covariance: {covariance:.6f}",
        f"Pearson correlation: {fmt(correlation)}",
        "Interpretation: the paired sample shows a positive linear association. "
        "Correlation alone does not prove causation.",
        "",
        "3. Gradient descent (standardized inputs, 1000 iterations)",
    ]
    for rate, (w, b, losses, final_loss) in runs.items():
        lines.append(
            f"Learning rate {rate}: final MSE={final_loss:.8f}, "
            f"w={w:.6f}, b={b:.6f}, iterations completed={len(losses)}"
        )
    loss01, loss10 = runs[0.01][3], runs[0.1][3]
    better_rate = 0.01 if loss01 < loss10 else 0.1
    lines.append(
    "Comparison: Both learning rates converged to nearly identical "
    "final losses. The learning rate 0.1 converged faster, while 0.01 "
    "converged more gradually. This demonstrates how learning rate "
    "affects convergence speed."
    )

    lines += [
        "",
        "4. Outlier test (last study-hour value changed from 5.0 to 25.0)",
        f"Original mean: {study_stats['mean']:.6f}; outlier mean: {outlier_stats['mean']:.6f}",
        f"Original median: {study_stats['median']:.6f}; outlier median: {outlier_stats['median']:.6f}",
        f"Original population variance: {study_stats['population_variance']:.6f}; "
        f"outlier population variance: {outlier_stats['population_variance']:.6f}",
        "Observation: the extreme value pulls the mean and variance upward substantially, "
        "while the median changes less because it depends on the middle ordered values.",
        "",
        "5. Constant-vector test",
        f"Constant vector: {constant_hours.tolist()}",
        f"Standard deviation: {constant_std:.6f}",
        f"Correlation with quiz marks: {fmt(constant_corr)}",
        "Observation: correlation is undefined when one vector has zero standard deviation; "
        "the script handles this without division by zero.",
        "",
        "Variance convention: both population (ddof=0) and sample (ddof=1) variance are reported.",
    ]

    result_text = "\n".join(lines)
    output_file = OUTPUT_DIR / "results.txt"
    output_file.write_text(result_text, encoding="utf-8")
    print(result_text)

    plt.figure(figsize=(9, 5))
    for rate, (_, _, losses, _) in runs.items():
        plt.plot(range(1, len(losses) + 1), losses, label=f"Learning rate = {rate}")
    plt.xlabel("Iteration")
    plt.ylabel("Mean Squared Error (MSE)")
    plt.title("Gradient Descent: Loss vs Iteration")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plot_file = OUTPUT_DIR / "loss_comparison.png"
    plt.savefig(plot_file, dpi=150)
    plt.close()

    print(f"\nSaved results to: {output_file}")
    print(f"Saved loss plot to: {plot_file}")


if __name__ == "__main__":
    main()
