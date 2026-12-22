"""RBD variant parameter computation for the RBD method.

This module computes the reduced bootstrap sample size for each of the
six RB variants (RB1-RB6).  In the RBD method, the sample size of
each bootstrap subsample is **reduced** from n to m < n, where m is
derived from the (k1, k2) parameters of the original reduced bootstrap
framework.

Background
----------
The six (k1, k2) parameter pairs were originally defined as bounds on
the number of distinct observations in a size-n bootstrap sample:

    Pino-Mejías, R., Cubiles-de-la-Vega, M.D., López-Coello, M.,
    Silva-Ramírez, E.L., & Jiménez-Gamero, M.D. (2004). Bagging
    classification models with reduced bootstrap. LNCS 3138, 966-973.
    https://doi.org/10.1007/978-3-540-27868-9_106

    Pino-Mejías, R., Jiménez-Gamero, M.D., Cubiles-de-la-Vega, M.D.,
    & Pascual-Acosta, A. (2008). Reduced bootstrap aggregating of
    learning algorithms. Pattern Recognition Letters, 29(3), 265-271.
    https://doi.org/10.1016/j.patrec.2007.10.002

The RBD method reinterprets these parameters as a strategy to
**reduce the subsample size** instead.  Specifically, the k1 value
from RB3 is used as the subsample size m in the paper below (Eq. 3):

    Silva-Ramírez, E.L., Cabrera-Sánchez, J.F., & López-Coello, M.
    (2025). REDIBAGG: Reducing the training set size in ensemble
    machine learning-based prediction models. Engineering Applications
    of Artificial Intelligence, 149, 110382.
    https://doi.org/10.1016/j.engappai.2025.110382

"""

from math import e

# Classical bootstrap inclusion probability and its complement.
# In standard bootstrap, each observation has probability p of appearing
# at least once, and E[d_n] ≈ n·p distinct observations are expected.
P = 1 - 1 / e   # ≈ 0.632
Q = 1 - P       # ≈ 0.368

# Range variants: subsample size = k2 - k1  (the width of the interval).
# Point variants: subsample size = k1       (a single fixed value).
RANGE_VARIANTS = {1, 2, 6}
POINT_VARIANTS = {3, 4, 5}


def RBD_params(variant, n):
    """Compute (k1, k2) parameters for an RBD variant.

    The six variants were defined in Table 1 of Pino-Mejías et al.
    (2004), with p = 1 - 1/e and q = 1 - p:
      
    +------+------+-------------------------- --+-----------------------------+
    | Var. | Name | k1                          | k2                          |
    +------+------+-----------------------------+-----------------------------+
    |  1   | RB1  | 1                           | n                           |
    |  2   | RB2  | floor(n·p - sqrt(n·p·q)) +1 | n                           |
    |  3   | RB3  | floor(n·p - sqrt(n·p·q)) +1 | floor(n·p + sqrt(n·p·q))    |
    |  4   | RB4  | floor(n·p) + 1              | floor(n·p) + 1              |
    |  5   | RB5  | floor(n·p + sqrt(n·p·q)) +1 | floor(n·p + sqrt(n·p·q)) +1 |
    |  6   | RB6  | floor(n·p + sqrt(n·p·q)) +1 | n                           |
    +------+------+-----------------------------+-----------------------------+
    
    In the RBD context, these parameters are used to derive the
    reduced subsample size via :func:`RBD_sample_size`.

    Parameters
    ----------
    variant : int
        RBD variant (1-6).
    n : int
        Original training set size (must be >= 2).

    Returns
    -------
    k1 : int
        Lower parameter.
    k2 : int
        Upper parameter.

    Raises
    ------
    ValueError
        If variant is not in 1-6 or n < 2.
    """
    if variant not in range(1, 7):
        raise ValueError(f"variant must be 1-6, got {variant}")
    if n < 2:
        raise ValueError(f"n must be >= 2, got {n}")
        
    # std(d_n) under classical bootstrap: sqrt(n·p·q)
    np = n * P 
    sqrt_npq = (np * Q) ** 0.5


    mu_f  = int(np)                    # floor(n·p)
    lo    = int(np - sqrt_npq)         # floor(n·p − √(n·p·q))
    hi    = int(np + sqrt_npq)         # floor(n·p + √(n·p·q))

    if variant == 1:   k1, k2 = 1,        n           # RB1
    elif variant == 2: k1, k2 = lo + 1,   n           # RB2
    elif variant == 3: k1, k2 = lo + 1,   hi          # RB3  
    elif variant == 4: k1, k2 = mu_f + 1, mu_f + 1    # RB4
    elif variant == 5: k1, k2 = hi + 1,   hi + 1      # RB5
    elif variant == 6: k1, k2 = hi + 1,   n           # RB6

    return k1, k2



def RBD_sample_size(variant, n):
    """Compute the reduced bootstrap subsample size for a given variant.

    For **point variants** (RB3, RB4, RB5), the subsample size is determined by k1.
    For **range variants** (RB1, RB2, RB6), where k1 < k2, the subsample size
    is equal to k2 - k1.
    
    The REDIBAGG method (Silva-Ramírez et al., 2025) uses variant 3
    (RB3), yielding a subsample size of:

        m = floor(n·p - sqrt(n·p·q)) + 1    (≈ 0.632n - sqrt(0.232n))

    which represented an average reduction of approximately 25% in the training subset 
    size compared to the original size.
    
    Parameters
    ----------
    variant : int
        RBD variant (1-6).
    n : int
        Original training set size.

    Returns
    -------
    int
        Reduced subsample size (>= 1).

    Examples
    --------
    >>> RBD_sample_size(3, 1000)  # REDIBAGG default
    618
    >>> RBD_sample_size(3, 1000) / 1000  # ~38% reduction
    0.618
    >>> RBD_sample_size(1, 1000)  # RB1 = standard bagging (no reduction)
    999
    """
    k1, k2 = RBD_params(variant, n)
    size = (k2 - k1) if variant in RANGE_VARIANTS else k1
    return max(1, int(round(size)))


def size_reduction_pct(variant, n):
    """Percentage of size reduction compared to the original training set.

    Computed as: (1 - m/n) * 100, where m is the reduced subsample size.

    Parameters
    ----------
    variant : int
        RBD variant (1-6).
    n : int
        Original training set size.

    Returns
    -------
    float
        Percentage of reduction (0.0 = no reduction, higher = more).

    Examples
    --------
    >>> size_reduction_pct(3, 1000)  # ~38% reduction
    38.2
    >>> size_reduction_pct(1, 1000)  # RB1 = essentially no reduction
    0.1
    """
    m = RBD_sample_size(variant, n)
    return round((1 - m / n) * 100, 1)
