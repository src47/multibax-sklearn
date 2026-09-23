import numpy as np
import pytest
from sklearn.gaussian_process.kernels import Matern
from sklearn.preprocessing import MinMaxScaler

import multibax
from multibax import (
    MGPR,
    MultibandUnion,
    MultibandIntersection,
    PercentileSet1D,
    get_n_obtained,
    get_jaccard_posterior,
)


def test_package_imports():
    assert hasattr(multibax, "MGPR")


def identity_scalers(n_x=1, n_y=2):
    # Fit on [0, 1] range so inverse_transform is the identity for values in [0, 1]
    x_scaler = MinMaxScaler().fit(np.array([[0] * n_x, [1] * n_x]))
    y_scaler = MinMaxScaler().fit(np.array([[0] * n_y, [1] * n_y]))
    return [x_scaler, y_scaler]


def test_mgpr_fit_predict_output_shape():
    # 10 points, 1 input feature, 2 output properties
    X_train = np.linspace(0, 1, 10).reshape(-1, 1)
    Y_train = np.column_stack([np.sin(X_train.ravel()), np.cos(X_train.ravel())])

    model = MGPR(kernel_list=[Matern(), Matern()])
    model.fit(X_train, Y_train)

    X_test = np.linspace(0, 1, 5).reshape(-1, 1)
    mean, std = model.predict(X_test)

    assert mean.shape == (5, 2)
    assert std.shape == (5, 2)
    assert np.all(std >= 0)


def test_multiband_union_returns_known_targets():
    # y[:,0] in [0.4, 0.6] OR y[:,1] in [0.7, 0.9] — scalers are identity so thresholds map directly
    X = np.linspace(0, 1, 5).reshape(-1, 1)
    Y = np.array(
        [
            [0.1, 0.1],  # neither
            [0.2, 0.2],  # neither
            [0.5, 0.2],  # idx 2: y0 in [0.4, 0.6]
            [0.1, 0.8],  # idx 3: y1 in [0.7, 0.9]
            [0.5, 0.8],  # idx 4: both
        ]
    )
    algo = MultibandUnion(
        {"scalers": identity_scalers(), "threshold_bounds": [(0.4, 0.6), (0.7, 0.9)]}
    )
    result = algo.identify_subspace(f_x=Y, x=X)
    assert set(result) == {2, 3, 4}


def test_multiband_intersection_requires_all_bands():
    # only points where y0 in [0.4, 0.6] AND y1 in [0.7, 0.9] → only idx 4
    X = np.linspace(0, 1, 5).reshape(-1, 1)
    Y = np.array(
        [
            [0.1, 0.1],  # neither
            [0.2, 0.2],  # neither
            [0.5, 0.2],  # y0 in band, y1 not
            [0.1, 0.8],  # y0 not in band, y1 in band
            [0.5, 0.8],  # both in band
        ]
    )
    algo = MultibandIntersection(
        {"scalers": identity_scalers(), "threshold_bounds": [(0.4, 0.6), (0.7, 0.9)]}
    )
    result = algo.identify_subspace(f_x=Y, x=X)
    assert set(result) == {4}


def test_percentile_set_returns_top_k():
    # top 40% of [1,2,3,4,5] → values >= 4 → indices 3 and 4
    X = np.linspace(0, 1, 5).reshape(-1, 1)
    Y = np.array([[1], [2], [3], [4], [5]], dtype=float)
    algo = PercentileSet1D(
        {"scalers": identity_scalers(n_y=1), "percentile_threshold": 60}
    )
    result = algo.identify_subspace(f_x=Y, x=X)
    assert set(result) == {3, 4}


def test_get_n_obtained_counts_overlap():
    assert get_n_obtained([0, 1, 2, 5], [1, 2, 3]) == 2


def test_get_jaccard_posterior_perfect_match():
    assert get_jaccard_posterior([1, 2, 3], [1, 2, 3]) == pytest.approx(1.0)


def test_get_jaccard_posterior_no_overlap():
    assert get_jaccard_posterior([1, 2], [3, 4]) == pytest.approx(0.0)
