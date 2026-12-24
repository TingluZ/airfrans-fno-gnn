import numpy as np
import pytest

from afrans.naming import FEATURE_NAMES, NU_AIR, feature_matrix, features, parse


def test_four_digit():
    c = parse("airFoil2D_SST_85.752_6.341_0.382_6.715_8.448")
    assert c.family == 4
    assert (c.u, c.aoa) == (85.752, 6.341)
    assert c.camber == 0.382 and c.design_lift == 0.0 and c.reflex == 0.0
    assert c.position == pytest.approx(0.6715)   # p is in tenths of chord
    assert c.thickness == 8.448
    assert c.reynolds == pytest.approx(85.752 / NU_AIR)


def test_five_digit():
    c = parse("airFoil2D_SST_31.812_1.334_0.371_3.287_0.0_19.548")
    assert c.family == 5
    assert (c.u, c.aoa) == (31.812, 1.334)
    assert c.camber == 0.0 and c.design_lift == 0.371 and c.reflex == 0.0
    assert c.position == pytest.approx(3.287 / 20)   # P is in twentieths of chord
    assert c.thickness == 19.548


def test_negative_angle():
    assert parse("airFoil2D_SST_58.831_-3.563_2.815_4.916_10.078").aoa == -3.563


@pytest.mark.parametrize("bad", [
    "airFoil2D_SST_1_2_3_4",            # too few numbers
    "airFoil2D_SST_1_2_3_4_5_6_7",      # too many
    "airFoil2D_SST_1_2_x_4_5",          # not a number
    "something_else_1_2_3_4_5",         # wrong prefix
])
def test_bad_names_raise(bad):
    with pytest.raises(ValueError):
        parse(bad)


def test_features_order_and_values():
    f = features(parse("airFoil2D_SST_58.831_-3.563_2.815_4.916_10.078"))
    d = dict(zip(FEATURE_NAMES, f))
    assert len(f) == len(FEATURE_NAMES)
    assert d["aoa"] == -3.563 and d["aoa_abs"] == 3.563
    assert d["aoa_sq"] == pytest.approx(3.563 ** 2)
    assert d["is_5digit"] == 0.0
    assert d["log_re"] == pytest.approx(np.log(58.831 / NU_AIR))


def test_feature_matrix_shape():
    X = feature_matrix([
        "airFoil2D_SST_85.752_6.341_0.382_6.715_8.448",
        "airFoil2D_SST_31.812_1.334_0.371_3.287_0.0_19.548",
    ])
    assert X.shape == (2, len(FEATURE_NAMES))
    assert X[1, FEATURE_NAMES.index("is_5digit")] == 1.0
