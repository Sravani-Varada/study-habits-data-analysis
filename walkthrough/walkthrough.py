"""Separate reproduction of the Sheet 3-style hands-on walkthrough."""

import numpy as np


def main():
    # Sample paired inputs supplied in the Week 02 assignment clarification.
    study_hours = np.array([1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 5.0])
    quiz_marks = np.array([42, 48, 55, 62, 68, 74, 81, 88])

    print("SHEET 3 WALKTHROUGH REPRODUCTION")
    print("--------------------------------")
    print("Study hours:", study_hours.tolist())
    print("Quiz marks:", quiz_marks.tolist())
    print(f"Study hours mean: {np.mean(study_hours):.4f}")
    print(f"Study hours median: {np.median(study_hours):.4f}")
    print(f"Study hours population variance: {np.var(study_hours, ddof=0):.4f}")
    print(f"Study hours sample variance: {np.var(study_hours, ddof=1):.4f}")
    print(f"Dot product: {np.dot(study_hours, quiz_marks):.4f}")
    print(f"Population covariance: {np.cov(study_hours, quiz_marks, ddof=0)[0, 1]:.4f}")

    if np.std(study_hours) == 0 or np.std(quiz_marks) == 0:
        print("Correlation: undefined (zero standard deviation)")
    else:
        print(f"Pearson correlation: {np.corrcoef(study_hours, quiz_marks)[0, 1]:.6f}")


if __name__ == "__main__":
    main()
