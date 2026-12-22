"""RBD — Reduced Bootstrap Dimension resampling for machine learning.

Python implementation of the Reduced Bootstrap Dimension (RBD) resampling
method and its six variants.

Associated research paper:

    RBD: A Python library for reduced bootstrap resampling with six variants
         for machine learning algorithms


Originally introduced in the REDIBAGG framework:

    Silva-Ramírez, E.L., Cabrera-Sánchez, J.F., & López-Coello, M.
    (2025). REDIBAGG: Reducing the training set size in ensemble
    machine learning-based prediction models. Engineering Applications
    of Artificial Intelligence, 149, 110382.
    https://doi.org/10.1016/j.engappai.2025.110382

Based on the reduced bootstrap framework from:
    
    Pino-Mejías et al. (2004). Bagging classification models with
    reduced bootstrap. LNCS 3138, 966-973.
    Pino-Mejías et al. (2008). Reduced bootstrap aggregating of
    learning algorithms. Pattern Recognition Letters, 29(3), 265-271.
   
"""

from .variants import RBD_params, RBD_sample_size, size_reduction_pct
from .sampler import RBDSampler

__version__ = "0.1.0"
__all__ = [
    "RBD_params",
    "RBD_sample_size",
    "size_reduction_pct",
    "RBDSampler",
]
