import numpy as np
import pytest

from analysis.feedback import discordance, factorial


def test_conditional_probabilities():
    assert discordance([1, 0], [1, 0]) == dict(gained=0, lost=0, p=1.0)
    assert discordance([0] * 8, [1] * 8)["p"] == 2 / 256
    assert discordance([0] * 7 + [1], [1] * 7 + [0])["p"] == 18 / 256
    assert discordance([0, 1], [1, 0])["p"] == 1
    with pytest.raises(ValueError):
        discordance([0, 0], [1])
    with pytest.raises(ValueError):
        discordance([0, 1], [1, 0.5])


def test_crossed_paths_and_interaction():
    # Only the call matters in row 1. Only the cache matters in row 2.
    # Both are needed in row 3. Each receives half of the interaction.
    data = {
        "raw": np.array([0, 0, 0]),
        "frame": np.array([1, 1, 1]),
        "raw_on_frame": np.array([0, 1, 0]),
        "frame_on_raw": np.array([1, 0, 0]),
        "raw_hidden": np.array([0, 0, 1]),
        "frame_hidden": np.array([0, 1, 0]),
    }
    z = factorial(data)
    np.testing.assert_allclose(z["transcript"], [1, 0, 0.5])
    np.testing.assert_allclose(z["cache"], [0, 1, 0.5])
    np.testing.assert_allclose(z["hidden"], [0, 1, -1])
    np.testing.assert_allclose(z["live_minus_hidden"], [1, 0, 2])
