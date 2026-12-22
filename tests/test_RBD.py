"""Tests for the RBD (Reduced Bootstrap Dimension) library."""

import math
import numpy as np
import pandas as pd
import pytest
from sklearn.base import clone
from sklearn.tree import DecisionTreeClassifier

from RBD import RBDSampler, RBD_params, RBD_sample_size, size_reduction_pct


# ── Variants ──

class TestVariants:
    def test_invalid_variant(self):
        with pytest.raises(ValueError):
            RBD_params(0, 100)

    def test_invalid_n(self):
        with pytest.raises(ValueError):
            RBD_params(1, 1)

    def test_variant1_full_range(self):
        """RB1: k1=1, k2=n."""
        k1, k2 = RBD_params(1, 100)
        assert k1 == 1 and k2 == 100

    @pytest.mark.parametrize("v", [2, 6])
    def test_lower_trimmed(self,v):
        """RB2 and RB6: k1 > 1, k2 = n."""
        k1, k2 = RBD_params(v, 100)
        assert k1 > 1
        assert k2 == 100

    def test_variant3_central_band(self):
        """RB3: k1 > 1, k2 < n."""
        k1, k2 = RBD_params(3, 100)
        assert k1 > 1
        assert k2 < 100

    @pytest.mark.parametrize("v", [4, 5])
    def test_point_variants(self, v):
        """Point variants have k1 = k2."""
        k1, k2 = RBD_params(v, 200)
        assert k1 == k2

    @pytest.mark.parametrize("v", [1, 2, 3, 4, 5, 6])
    def test_bounds_valid(self, v):
        """k1 and k2 must satisfy 1 <= k1 <= k2 <= n."""
        n = 200
        k1, k2 = RBD_params(v, n)
        assert 1 <= k1 <= k2 <= n


# ── Sample size (RBD strategy) ──

class TestSampleSize:
    @pytest.mark.parametrize("v", [1, 2, 3, 4, 5, 6])
    def test_positive_sample_size(self, v):
        """The subsample size must satisfy 1 <= m < n."""
        n = 200
        assert 1 <= RBD_sample_size(v, n) < n

    def test_variant1_largest(self):
        """RB1 should give the largest sample size (≈ n)."""
        sizes = {v: RBD_sample_size(v, 500) for v in range(1, 7)}
        assert sizes[1] == max(sizes.values())

    def test_variant3_redibagg_formula(self):
        """RB3 sample size matches m = floor(np - sqrt(npq)) + 1."""
        n = 1257
        p = 1 - 1 / math.e
        q = 1 - p
        expected_m = math.floor(n * p - math.sqrt(n * p * q)) + 1
        assert RBD_sample_size(3, n) == expected_m

    def test_variant3_size_reduction(self):
        """Verify the expected size reduction for RB3, the variant used in REDIBAGG, with n=1000."""
        n = 1000
        m = RBD_sample_size(3, n)
        reduction = (1 - m / n) * 100
        assert reduction == pytest.approx(38.3)
            
    @pytest.mark.parametrize("v, expected_m", [
        (1, 999),
        (2, 383),
        (3, 617),
        (4, 633),
        (5, 648),
        (6, 352),
    ])
    def test_expected_sample_sizes(self, v, expected_m):
        """Verify the expected subsample size for each variant with n=1000."""
        assert RBD_sample_size(v, 1000) == expected_m
          
    @pytest.mark.parametrize("v, expected_pct", [
        (1, 0.1),
        (2, 61.7),
        (3, 38.3),
        (4, 36.7),
        (5, 35.2),
        (6, 64.8),
    ])
    def test_size_reduction_pct(self, v, expected_pct):
        """Verify the percentage of subsample size reduction for each variant."""
        assert size_reduction_pct(v, 1000) == pytest.approx(expected_pct)


# ── Sampler ──

class TestSampler:
    @pytest.fixture
    def data(self):
        rng = np.random.RandomState(42)
        return rng.randn(200, 5), rng.randint(0, 2, 200)

    @pytest.fixture
    def pandas_data(self, data):
        """Fixture for testing compatibility with pandas."""
        X_np, y_np = data
        return pd.DataFrame(X_np), pd.Series(y_np)

    @pytest.mark.parametrize("v", [1, 2, 3, 4, 5, 6])
    def test_fit_attributes(self, data, v):
        """Verify the fitted attributes for each variant."""
        X, y = data
        s = RBDSampler(variant=v, B=10).fit(X)

        assert hasattr(s, "k1_")
        assert hasattr(s, "k2_")
        assert hasattr(s, "sample_size_")

        assert (s.k1_, s.k2_) == RBD_params(v, len(X))
        assert s.sample_size_ == RBD_sample_size(v, len(X))

    def test_default_variant_is_3(self):
        """Default variant should be 3 (REDIBAGG)."""
        s = RBDSampler()
        assert s.variant == 3

    def test_default_B_is_20(self):
        """Default B should be 20 (as in REDIBAGG)."""
        s = RBDSampler()
        assert s.B == 20

    def test_sample_count(self, data):
        """sample_indices() returns exactly B samples."""
        X, y = data
        s = RBDSampler(variant=3, B=25, random_state=0).fit(X)
        assert len(s.sample_indices()) == 25

    @pytest.mark.parametrize("v", [1, 2, 3, 4, 5, 6])
    def test_sample_size_is_m(self, data, v):
        """Each bootstrap sample has size m (< n)."""
        X, y = data
        n = X.shape[0]
        s = RBDSampler(variant=v, B=10, random_state=0).fit(X)

        assert 1 <= s.sample_size_ < n
        for sample in s.sample_indices():
            assert len(sample["train"]) == s.sample_size_
  
    @pytest.mark.parametrize("v", [1, 2, 3, 4, 5, 6])
    def test_sampling_with_replacement(self, data, v):
        """Bootstrap replicates may contain repeated training indices."""
        X, y = data
        s = RBDSampler(variant=v, B=10, random_state=0).fit(X)

        assert any(
            len(np.unique(sample["train"])) < len(sample["train"])
            for sample in s.sample_indices()
        )

    def test_oob_indices_disjoint(self, data):
        """OOB indices must not appear in train indices."""
        X, y = data
        s = RBDSampler(variant=3, B=5, random_state=0).fit(X)
        for sample in s.sample_indices():
            unique_train = np.unique(sample["train"])
            overlap = np.intersect1d(unique_train, sample["oob"])
            assert len(overlap) == 0

    def test_train_plus_oob_cover_all(self, data):
        """Union of distinct train indices and OOB indices = {0,...,n-1}."""
        X, y = data
        n = X.shape[0]
        s = RBDSampler(variant=3, B=5, random_state=0).fit(X)
        for sample in s.sample_indices():
            all_idx = np.union1d(np.unique(sample["train"]), sample["oob"])
            np.testing.assert_array_equal(all_idx, np.arange(n))

    def test_oob_is_larger_than_standard(self, data):
        """RB3 produces a higher OOB fraction than expected under standard bootstrap."""
        X, y = data
        n = X.shape[0]
        s = RBDSampler(variant=3, B=10, random_state=0).fit(X)
        for sample in s.sample_indices():
            # Expected OOB fraction under standard bootstrap: approximately 36.8%
            oob_fraction = len(sample["oob"]) / n
            assert oob_fraction > 0.37

    def test_reproducibility(self, data):
        X, y = data
        s1 = RBDSampler(variant=3, B=5, random_state=42).fit(X)
        s2 = RBDSampler(variant=3, B=5, random_state=42).fit(X)
        for a, b in zip(s1.sample_indices(), s2.sample_indices()):
            np.testing.assert_array_equal(a["train"], b["train"])
            np.testing.assert_array_equal(a["oob"], b["oob"])
            

    def test_fit_resample_returns_list_of_tuples(self, data):
        """fit_resample must return a list of B resampled (X, y) tuples."""
        X, y = data
        s = RBDSampler(variant=3, B=10, random_state=0)
        resampled_list = s.fit_resample(X, y)
        
        assert isinstance(resampled_list, list)
        assert len(resampled_list) == 10
        for pair in resampled_list:
            assert isinstance(pair, tuple)
            assert len(pair) == 2  # (X_b, y_b)
         
    @pytest.mark.parametrize("v", [1, 2, 3, 4, 5, 6])
    def test_fit_resample_shape(self, data, v):
        """Each pair in the returned list must have the reduced subsample size m."""
        X, y = data
        s = RBDSampler(variant=v, B=5, random_state=0)
        resampled_list = s.fit_resample(X, y)

        for X_b, y_b in resampled_list:
            assert X_b.shape[0] == s.sample_size_
            assert X_b.shape[0] < X.shape[0]
            assert X_b.shape[1] == X.shape[1]
            assert y_b.shape[0] == s.sample_size_
            
    @pytest.mark.parametrize("v", [1, 2, 3, 4, 5, 6])
    def test_resampling_consistency(self, data, v):
        """Verify consistency between sample_indices and fit_resample."""
        X, y = data

        s1 = RBDSampler(variant=v, B=5, random_state=42).fit(X)
        index_sets = s1.sample_indices()

        s2 = RBDSampler(variant=v, B=5, random_state=42)
        subsamples = s2.fit_resample(X, y)

        for sample, (X_b, y_b) in zip(index_sets, subsamples):
            np.testing.assert_array_equal(X_b, X[sample["train"]])
            np.testing.assert_array_equal(y_b, y[sample["train"]])

    def test_fit_resample_with_pandas(self, pandas_data):
        """fit_resample must correctly handle pandas DataFrames and Series."""
        X_df, y_series = pandas_data
        s = RBDSampler(variant=3, B=5, random_state=0)
        resampled_list = s.fit_resample(X_df, y_series)
        
        X_b, y_b = resampled_list[0]
        assert isinstance(X_b, pd.DataFrame)
        assert isinstance(y_b, pd.Series)
        assert X_b.shape[0] == s.sample_size_

    def test_clone(self, data):
        X, y = data
        s = RBDSampler(variant=2, B=10, random_state=0).fit(X)
        cloned = clone(s)
        assert not hasattr(cloned, "k1_")
        cloned.fit(X)
        assert hasattr(cloned, "k1_")


# ── Integration ──

class TestIntegration:
    @pytest.mark.parametrize("v", [1, 2, 3, 4, 5, 6])
    def test_integration_with_decision_tree(self, v):
        """Integration test involving ensemble training using fit_resample."""
        rng = np.random.RandomState(0)
        X = rng.randn(100, 4)
        y = rng.randint(0, 2, size=100)

        sampler = RBDSampler(variant=v, B=10, random_state=0)
	# fit_resample returns a list of tuples
        resampled_list = sampler.fit_resample(X, y)

        for X_b, y_b in resampled_list:
            clf = DecisionTreeClassifier(random_state=0)
            clf.fit(X_b, y_b)
            preds = clf.predict(X[:10])
            assert len(preds) == 10
