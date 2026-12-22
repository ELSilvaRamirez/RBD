"""RBD sampler — generates B reduced-size bootstrap index sets and their B resampled (X, y) pairs.

Implements the RBD (Reduced Bootstrap Dimension) resampling strategy with its six variants.

Associated research paper:

    RBD: A Python library for reduced bootstrap resampling with six variants
         for machine learning algorithms

from the REDIBAGG method:

    Silva-Ramírez, E.L., Cabrera-Sánchez, J.F., & López-Coello, M.
    (2025). REDIBAGG: Reducing the training set size in ensemble
    machine learning-based prediction models. Engineering Applications
    of Artificial Intelligence, 149, 110382.
    https://doi.org/10.1016/j.engappai.2025.110382

Standard Bagging draws B bootstrap samples of size n (same as the
training set).  RBD instead draws samples of **reduced size**
m < n, where m is derived from the classical bootstrap probability
p = 1 - 1/e ≈ 0.632. 

Example:

    m = floor(n·p - sqrt(n·p·q)) + 1       (Eq. 3 in the REDIBAGG method)

    This yields approximately a 25% reduction in subsample size, which
    translates into significant training time savings (up to 70% on large
    datasets) without compromising classification accuracy.

    The (k1, k2) parameters underlying this formula originate from the
    reduced bootstrap framework of Pino-Mejías et al. (2004, 2008).
"""

import numpy as np
from sklearn.base import BaseEstimator
from sklearn.utils import check_random_state
from sklearn.utils.validation import check_array, check_consistent_length

from .variants import RBD_params, RBD_sample_size


class RBDSampler(BaseEstimator):
    """Generates B reduced-size bootstrap index sets and their B 
       resampled (X, y) pairs using the RBD strategy.

    Each generated sample has size m < n, drawn with replacement from
    the original n training observations.  The reduced size m is
    determined by the chosen RBD variant (default: variant 3, which
    corresponds to the REDIBAGG method).

    Parameters
    ----------
    variant : int, default=3
        RBD variant (1-6). See :func:`RBD_params` for the full table.
    B : int, default=20
        Number of bootstrap iterations.  Silva-Ramírez et al. (2025)
        found B=20 to offer a good accuracy/speed trade-off.
    random_state : int or None, default=None
        Seed for reproducibility.

    Attributes
    ----------
    n_samples_ : int
        Number of observations in the original training set (n).
    k1_ : int
        Lower RBD parameter.
    k2_ : int
        Upper RBD parameter.
    sample_size_ : int
        Reduced subsample size (m).

    Examples
    --------
    >>> from RBD import RBDSampler
    >>> import numpy as np
    >>> X = np.random.randn(1000, 10)
    >>> sampler = RBDSampler(variant=3, B=20, random_state=42)
    >>> sampler.fit(X)
    RBDSampler(random_state=42)
    >>> sampler.sample_size_          # ~38% smaller than n
    618
    >>> samples = sampler.sample_indices()
    >>> len(samples)                  # B samples
    20
    >>> len(samples[0]["train"])      # each of size m
    618

    References
    ----------
    .. [1] Silva-Ramírez, E.L., Dorvigny-Dorvigny, D. & Cabrera-Sánchez, J.F.
           RBD: A Python library for reduced bootstrap resampling with six
           variants for machine learning algorithms. Submitted manuscript.
    .. [2] Silva-Ramírez et al. (2025). REDIBAGG: Reducing the training
           set size in ensemble ML-based prediction models. EAAI, 149.
    .. [3] Pino-Mejías et al. (2004). Bagging classification models with
           reduced bootstrap. LNCS 3138, 966-973.
    .. [4] Pino-Mejías et al. (2008). Reduced bootstrap aggregating of
           learning algorithms. Pattern Recognition Letters, 29(3), 265-271.
    """

    def __init__(self, variant=3, B=20, random_state=None):
        self.variant = variant
        self.B = B
        self.random_state = random_state
        
    def fit(self, X, y=None):
        """Compute RBD parameters from the training data.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Training data. Only n_samples is used to derive m.
        y : array-like of shape (n_samples,), default=None
            Training labels. Ignored by the sampler, but validated for length.

        Returns
        -------
        self : object
            Fitted sampler.
        """
        X = check_array(X, ensure_2d=True)
        if y is not None:
            check_consistent_length(X, y)
            
        self.n_samples_ = X.shape[0]
        self.k1_, self.k2_ = RBD_params(self.variant, self.n_samples_)
        self.sample_size_ = RBD_sample_size(self.variant, self.n_samples_)
        
        return self

           
    def sample_indices(self):
        """Generate B reduced bootstrap sample index sets.

        Each sample is a dict with:

        - ``"train"``: array of m indices drawn **with replacement** from
          {0, ..., n-1}.  May contain duplicates.
        - ``"oob"``: array of out-of-bag indices — the original
          observations that do **not** appear in the train indices.

        Returns
        -------
        list of dict
            B dicts, each with ``"train"`` and ``"oob"`` numpy arrays.
        """
        if not hasattr(self, 'n_samples_'):
            raise ValueError(
                "This RBDSampler instance is not fitted yet. "
                "Call 'fit' or 'fit_resamples' with the training data."
            )
        rng = check_random_state(self.random_state)
        n, m = self.n_samples_, self.sample_size_
        results = []
        for _ in range(self.B):
            # RBD: draw m indices with replacement (m < n).
            train_idx = rng.choice(n, size=m, replace=True)
            oob_idx = np.setdiff1d(np.arange(n), train_idx)
            results.append({"train": train_idx, "oob": oob_idx})
        return results

    def fit_resample(self, X, y):
        """Fit the sampler and return all B resampled (X, y) pairs.

        This method computes the RBD parameters and generates
        the complete set of B reduced-size bootstrap samples.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Training features.
        y : array-like of shape (n_samples,)
            Training labels/targets.

        Returns
        -------
        list of tuple (X_b, y_b)
            B pairs, each X_b : ndarray of shape (m, n_features)
                                Resampled rows m < n_samples, with replacement.
                          y_b : ndarray of shape (m,)
                                Corresponding labels.      
        """
        self.fit(X, y)
        indices_list = self.sample_indices()
        
        if hasattr(X, 'iloc'):
            return [
                (X.iloc[idx["train"]], y.iloc[idx["train"]] if hasattr(y, 'iloc') else y[idx["train"]]) 
                for idx in indices_list
            ]
        else:
            return [(X[idx["train"]], y[idx["train"]]) for idx in indices_list]
