# RBD

RBD: Reduced Bootstrap Dimension Resampling for Machine Learning

RBD is an open-source, model-agnostic Python library that implements the Reduced Bootstrap Dimension resampling strategy through six variants designed to reduce training subsample size and computational cost without compromising predictive accuracy.

## Main features

- Six reduced bootstrap resampling variants (RB1–RB6).
- Model-agnostic and reusable implementation.
- Sampling with replacement.
- Generation of training and out-of-bag indices.
- Direct generation of reduced bootstrap subsamples.
- Reproducible resampling through random-state control.
- Compatibility with NumPy, pandas, and scikit-learn.

## How it works

Classical bootstrap resampling draws **B** samples of size **n** from the original training set with replacement. RBD draws **B** subsamples of **reduced size m < n** with replacement, where the value of **m** depends on the selected variant. These variants are based on the RB1-RB6 schemes defined by Pino-Mejías et al. (2004), whose corresponding parameter values are used in the RBD context to derive the reduced subsample size. The original values ​​of *k1* and *k2* were defined as follows:

| Var. | Name | k1                          | k2                          |
|------|------|-----------------------------|-----------------------------|
|  1   | RB1  | 1                           | n                           |
|  2   | RB2  | floor(n·p - sqrt(n·p·q)) +1 | n                           |
|  3   | RB3  | floor(n·p - sqrt(n·p·q)) +1 | floor(n·p + sqrt(n·p·q))    |
|  4   | RB4  | floor(n·p) + 1              | floor(n·p) + 1              |
|  5   | RB5  | floor(n·p + sqrt(n·p·q)) +1 | floor(n·p + sqrt(n·p·q)) +1 |
|  6   | RB6  | floor(n·p + sqrt(n·p·q)) +1 | n                           |

where p = 1 - 1/e ≈ 0.632 and q = 1 - p ≈ 0.3679.


## Variants

For the range variants (RB1, RB2, and RB6) implemented in RBD, the subsample size is determined by the width of the interval, *m = k2 − k1*, whereas for the point variants (RB3, RB4, and RB5), the subsample size is determined by a single fixed value, *m = k1*. **Variant 3 (RB3)** was selected in REDIBAGG for empirical evaluation (Silva-Ramírez et al., 2025).

| Var. | Name | Subsample size         | Type  | Theoretical reduction |
|------|------|------------------------|-------|-----------------------|
| 1    | RB1  | m = n - 1              | Range | ≈ 0%                  |
| 2    | RB2  | m ≈ n·q + √(n·p·q)     | Range | ≈ p - √(p·q / n)      |
| 3    | RB3  | m ≈ n·p - √(n·p·q)     | Point | ≈ q + √(p·q / n)      |
| 4    | RB4  | m ≈ n·p                | Point | ≈ q ≈ 36.8%           |
| 5    | RB5  | m ≈ n·p + √(n·p·q)     | Point | ≈ q - √(p·q / n)      |
| 6    | RB6  | m ≈ n·q - √(n·p·q)     | Range | ≈ p + √(p·q / n)      |

## Install

<!--
Install RBD via pip:

```bash
pip install RBD
```


Alternatively,

-->

Install directly from the GitHub repository:

```bash
git clone https://github.com/elsilvaramirez/RBD
cd RBD
pip install .
```
For development and testing:

```bash
pip install -e ".[dev]"
```

## Usage

RBD provides two ways to generate reduced bootstrap replicates: returning resampled indices or directly obtaining the corresponding subsamples. Both approaches allow users to integrate reduced bootstrap resampling into existing machine learning workflows independently of
the learning algorithm.

The following examples assume that `X_train`, `y_train`, and `X_test` are already available as NumPy arrays.

```python
import numpy as np
from sklearn.tree import DecisionTreeClassifier
from RBD import RBDSampler, RBD_sample_size, size_reduction_pct

# --- Check subsample size for a dataset of 1000 observations ---
m = RBD_sample_size(variant=3, n=1000)
print(f"Subsample size: {m} (from n=1000)")       # 617
print(f"Reduction: {size_reduction_pct(3, 1000)}%")  # ~38%

# --- Use with any scikit-learn learner ---
sampler = RBDSampler(variant=3, B=20, random_state=42)
sampler.fit(X_train)
index_sets = sampler.sample_indices()  # 20 dicts with {train, oob}

# Train B trees on reduced subsamples
trees = []
for s in index_sets:
    tree = DecisionTreeClassifier(random_state=42).fit(X_train[s["train"]], y_train[s["train"]])
    trees.append(tree)

# Majority vote for prediction
predictions = np.array([t.predict(X_test) for t in trees])
def get_mode(x):
    values, counts = np.unique(x, return_counts=True)
    return values[np.argmax(counts)]

y_pred = np.apply_along_axis(
    get_mode, axis=0, arr=predictions
)
```

The reduced bootstrap subsamples can also be obtained directly using the `fit_resample()` method:

```python
sampler = RBDSampler(variant=3, B=20, random_state=42)
subsamples = sampler.fit_resample(X_train, y_train)

trees = [
    DecisionTreeClassifier(random_state=42).fit(X_b, y_b)
    for X_b, y_b in subsamples
]
```

## References

1. **Silva-Ramírez, E.L., Dorvigny-Dorvigny, D. & Cabrera-Sánchez, J.F.**
   RBD: A Python library for reduced bootstrap resampling with six variants for machine learning algorithms. Submitted manuscript.

2. **Silva-Ramírez, E.L., Cabrera-Sánchez, J.F., & López-Coello, M.**
   (2025). REDIBAGG: Reducing the training set size in ensemble machine learning-based prediction models. *Engineering Applications of Artificial Intelligence*, 149, 110382.
   [doi:10.1016/j.engappai.2025.110382](https://doi.org/10.1016/j.engappai.2025.110382)

3. **Pino-Mejías, R., Cubiles-de-la-Vega, M.D., López-Coello, M.,
   Silva-Ramírez, E.L., & Jiménez-Gamero, M.D.** (2004). Bagging classification models with reduced bootstrap. *LNCS* 3138, 966-973.
   [doi:10.1007/978-3-540-27868-9_106](https://doi.org/10.1007/978-3-540-27868-9_106)

4. **Pino-Mejías, R., Jiménez-Gamero, M.D., Cubiles-de-la-Vega, M.D.,
   & Pascual-Acosta, A.** (2008). Reduced bootstrap aggregating of learning algorithms. *Pattern Recognition Letters*, 29(3), 265-271.
   [doi:10.1016/j.patrec.2007.10.002](https://doi.org/10.1016/j.patrec.2007.10.002)


## Tests

```bash
pip install -e ".[dev]"
pytest tests/test_RBD.py
```

## License

AGPL-3.0-or-later. See [LICENSE](LICENSE) for details.


## Citation

If you use this software, please cite both the software and the associated research papers. See [CITATION.cff](CITATION.cff).
