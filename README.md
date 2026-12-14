# Week 02 – Mathematics & Statistics for Machine Learning
## Study-time Statistics

This project implements the Week 02 practical assignment using Python, NumPy, and Matplotlib.

## Project structure

```text
week-02/
├── README.md
├── requirements.txt
├── main.py
├── walkthrough/
│   └── walkthrough.py
├── outputs/
│   └── (generated when you run the scripts)
└── .gitignore
```

## Dataset and provenance

The paired observations are a self-created synthetic example based on the values in the assignment clarification:

- `study_hours = [1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 5.0]`
- `quiz_marks = [42, 48, 55, 62, 68, 74, 81, 88]`

No external dataset or downloaded file is used.

## Requirements

- Python 3.9+
- NumPy
- Matplotlib

Install dependencies:

```bash
python -m pip install -r requirements.txt
```

## Run the independent practical task

From this folder:

```bash
python main.py
```

The script prints the calculated statistics and writes:
- `outputs/results.txt` – numerical results and observations
- `outputs/loss_comparison.png` – loss against iteration for learning rates 0.01 and 0.1

## Reproduce the walkthrough

The walkthrough is kept in a separate folder, as required:

```bash
python walkthrough/walkthrough.py
```

It reproduces the core calculations using the sample paired inputs shown above. The original Sheet 3 file was not supplied with this submission, so the sample values are used as the walkthrough inputs.

## Calculation conventions

- Mean: sum of values divided by the number of observations.
- Median: middle value after sorting (or average of the two middle values).
- Population variance: denominator `N` (`ddof=0`).
- Sample variance: denominator `N-1` (`ddof=1`).
- Standard deviation: square root of the population variance unless explicitly labelled sample standard deviation.
- Covariance: population covariance (`ddof=0`).
- Correlation: Pearson correlation coefficient.

Correlation describes association in the paired sample; it does not establish that study time causes higher marks.

## Gradient descent

A simple one-feature linear regression model is fitted to the paired observations:

`prediction = w * study_hours + b`

The parameters are updated using batch gradient descent and mean squared error (MSE). Both runs start from `w = 0` and `b = 0`, use the same data, and run for the same number of iterations. Only the learning rate changes (`0.01` versus `0.1`).

The plot compares the recorded training loss at each iteration. If a learning rate causes unstable or non-finite loss, the script reports it rather than hiding the result.

### Observation

Both learning rates (0.01 and 0.1) converged to nearly the same final
MSE of approximately 0.00998. However, the learning rate 0.1
converged faster, while 0.01 showed more gradual convergence.
A higher learning rate can speed up training, but excessively high
values may cause instability or divergence.

## Outlier and constant-vector tests

The outlier test changes the last study-hour value from `5.0` to `25.0`. It compares the original and modified mean, median, and population variance. A large outlier typically pulls the mean and variance more strongly than the median.

The constant-vector test uses eight values of `5`. Its standard deviation is zero, so Pearson correlation with a constant vector is undefined because the correlation denominator contains a zero standard deviation. The implementation handles this case by returning `None` and printing an explanation rather than dividing by zero.

## Expected files after execution

```text
outputs/
├── results.txt
└── loss_comparison.png
```


