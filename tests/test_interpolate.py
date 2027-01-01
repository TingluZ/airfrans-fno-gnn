import numpy as np
from scipy.spatial import Delaunay

from afrans.config import GridConfig
from afrans.interpolate import point_to_grid


def test_point_to_grid_recovers_query_coordinates():
    """Feed point_to_grid the points' own (x, y) as its 'values' and it
    must reproduce grid_cfg.mesh()'s exact query locations everywhere
    inside the convex hull. This is the manual sanity check that caught
    transposed-axis/moveaxis bugs during development, now automated so it
    can't silently regress."""
    cfg = GridConfig(grid_res_x=20, grid_res_y=10)

    rng = np.random.default_rng(0)
    pos = rng.uniform(
        low=[cfg.x_min, cfg.y_min], high=[cfg.x_max, cfg.y_max], size=(500, 2)
    )
    # guarantee the convex hull actually covers the whole grid box
    corners = np.array([[cfg.x_min, cfg.y_min], [cfg.x_max, cfg.y_min],
                        [cfg.x_min, cfg.y_max], [cfg.x_max, cfg.y_max]])
    pos = np.vstack([pos, corners])

    tri = Delaunay(pos)
    gx, gy = cfg.mesh()
    grid = point_to_grid(pos, tri, gx, gy)

    assert grid.shape == (2, *cfg.shape)
    assert np.allclose(grid[0], gx, atol=1e-4)
    assert np.allclose(grid[1], gy, atol=1e-4)


def test_point_to_grid_fill_value_used_outside_hull():
    """Query points entirely outside the data's convex hull must come
    back as fill_value, not extrapolated or left undefined."""
    # a tiny triangle in the corner of the domain -- most of the grid
    # box lies outside its convex hull
    cfg = GridConfig(grid_res_x=5, grid_res_y=5,
                     x_min=0.0, x_max=1.0, y_min=0.0, y_max=1.0)
    pos = np.array([[0.0, 0.0], [0.05, 0.0], [0.0, 0.05]])
    values = np.array([[1.0], [1.0], [1.0]])
    tri = Delaunay(pos)
    gx, gy = cfg.mesh()

    grid = point_to_grid(values, tri, gx, gy, fill_value=-1.0)

    assert grid[0, -1, -1] == -1.0  # far corner, well outside the tiny triangle


def test_grid_to_point_clamps_or_extrapolates_outside_the_box():
    """A field linear in x: inside the box both modes are exact; outside,
    clamp returns the edge value and extrapolate continues the line."""
    from afrans.interpolate import grid_to_point

    cfg = GridConfig(grid_res_x=11, grid_res_y=6, x_min=0.0, x_max=1.0, y_min=0.0, y_max=1.0)
    gx, _ = cfg.mesh()
    grid = gx[None].astype(np.float32)   # (1, H, W), value = x
    q = np.array([[0.5, 0.5], [1.5, 0.5], [-0.5, 2.0]])

    clamped = grid_to_point(grid, q, cfg, outside="clamp")[:, 0]
    extrap = grid_to_point(grid, q, cfg, outside="extrapolate")[:, 0]

    assert np.allclose(clamped, [0.5, 1.0, 0.0], atol=1e-6)
    assert np.allclose(extrap, [0.5, 1.5, -0.5], atol=1e-6)


def test_features_to_grid_matches_the_training_cache():
    """Inference must build the input grid the way cache.build_grid_cache does:
    raw values, physical 0 outside the hull, normalised afterwards. Normalising
    first and filling with 0 (the old inference path) gives different values
    in cells outside the hull."""
    from afrans.interpolate import features_to_grid
    from afrans.normalise import Normaliser

    cfg = GridConfig(grid_res_x=12, grid_res_y=8, x_min=0.0, x_max=1.0, y_min=0.0, y_max=1.0)
    rng = np.random.default_rng(1)
    pos = rng.uniform(0.2, 0.8, size=(200, 2))   # hull covers only the middle of the box
    feats = np.column_stack([pos, rng.normal(50.0, 5.0, size=(200, 5))])
    norm = Normaliser()
    norm.fit([feats], [feats[:, :4]])
    tri = Delaunay(pos)
    gx, gy = cfg.mesh()

    # cache.build_grid_cache + AirfRANSGridDataset.from_cache
    raw = point_to_grid(feats, tri, gx, gy, fill_value=np.nan)
    raw = np.nan_to_num(raw, nan=0.0)
    expected = (raw - norm.feature_mean.reshape(-1, 1, 1)) / norm.feature_std.reshape(-1, 1, 1)

    got = features_to_grid(feats, tri, norm, cfg)
    assert np.allclose(got, expected, atol=1e-4)

    old = point_to_grid(norm.transform_feature(feats), tri, gx, gy, fill_value=0.0)
    outside = np.isnan(point_to_grid(feats, tri, gx, gy, fill_value=np.nan)[0])
    assert outside.any()
    assert not np.allclose(old[:, outside], expected[:, outside], atol=1e-2)
