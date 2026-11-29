"""soup_analysis.data: the in-memory scores of one role."""

import numpy as np
import pytest
from analysis_support import role_data, tiny_arms

from soup_analysis.data import RoleData


def test_role_data_gives_arrays_builds_and_item_counts():
    data = role_data({("Full", 0): tiny_arms(4, builds=1), ("S4-avg", 50): tiny_arms(4)})
    assert data.n_items("math") == 4
    assert data.n_builds("S4-avg", 50) == 5
    assert data.n_builds("Full", 0) == 1
    assert data.arm("S4-avg", 50)["math"].shape == (5, 4)
    assert data.full("math").shape == (4,)
    assert data.has("S4-avg", 50) and not data.has("S4-avg", 25)
    assert data.arms_at(50) == ("S4-avg",)


def test_unknown_arm_names_what_is_missing():
    data = role_data({("Full", 0): tiny_arms(4, builds=1)})
    with pytest.raises(KeyError, match=r"S4-avg.*25"):
        data.arm("S4-avg", 25)


def test_role_data_rejects_full_missing():
    with pytest.raises(ValueError, match="Full"):
        RoleData(
            role="validation", item_ids={"math": (0, 1)}, scores={("S4-avg", 50): {"math": np.ones((5, 2), np.uint8)}}
        )


def test_role_data_rejects_a_wrong_width_a_non_binary_score_and_an_unknown_role():
    good = np.ones((1, 2), np.uint8)
    with pytest.raises(ValueError, match="width"):
        RoleData(
            role="validation", item_ids={"math": (0, 1)}, scores={("Full", 0): {"math": np.ones((1, 3), np.uint8)}}
        )
    with pytest.raises(ValueError, match="0 or 1"):
        RoleData(
            role="validation", item_ids={"math": (0, 1)}, scores={("Full", 0): {"math": np.array([[0, 2]], np.uint8)}}
        )
    with pytest.raises(ValueError, match="role"):
        RoleData(role="train", item_ids={"math": (0, 1)}, scores={("Full", 0): {"math": good}})
