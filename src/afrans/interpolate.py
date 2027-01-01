import numpy as np
from scipy.interpolate import LinearNDInterpolator, RegularGridInterpolator


def point_to_grid(values, tri, gx, gy, fill_value=0.0):
    """values: (N, C) at the points triangulated by tri → grid: (C, H, W) at (gx, gy)."""

    interp = LinearNDInterpolator(tri, values, fill_value=fill_value)
    result = interp(gx, gy)

    return np.moveaxis(result, 2, 0).astype(np.float32)


def grid_to_point(grid, query_pos, grid_cfg, outside="clamp"):
    """grid: (C, H, W) → (N, C) at query_pos (N, 2), bilinear inside the grid box.

    AirfRANS meshes reach slightly past the grid box (about 0.8% of the points), so
    some query points lie outside it. outside says what they get:
      "clamp":       the value at the nearest point of the box edge (default)
      "extrapolate": linear extrapolation from the edge cells, the behaviour of the
                     originally published FNO numbers; it can drift far from the
                     freestream a few cells out
    """
    if outside not in ("clamp", "extrapolate"):
        raise ValueError(f"outside must be 'clamp' or 'extrapolate', not {outside!r}")

    y_axis, x_axis = grid_cfg.axes()
    values = np.moveaxis(grid, 0, -1)

    interp = RegularGridInterpolator(
        (y_axis, x_axis),
        values,
        method="linear",
        bounds_error=False,
        fill_value=None,  # None -> linear extrapolation outside the box
    )

    q = np.asarray(query_pos, dtype=np.float64)[:, ::-1]   # (y, x) order
    if outside == "clamp":
        q = np.column_stack([np.clip(q[:, 0], grid_cfg.y_min, grid_cfg.y_max),
                             np.clip(q[:, 1], grid_cfg.x_min, grid_cfg.x_max)])
    return interp(q).astype(np.float32)


def features_to_grid(features, tri, normaliser, grid_cfg):
    """Raw (N, 7) features → normalised (7, H, W) grid, exactly as the training cache does it.

    The cache (cache.build_grid_cache) interpolates raw values, fills cells outside the
    mesh's convex hull with physical 0, and normalises afterwards, so those cells hold
    -mean/std. Normalising first and filling with 0 would give them the mean instead,
    and the model would see different inputs at inference than in training.
    Inside the hull the two orders agree, because normalising is affine per channel.
    """
    gx, gy = grid_cfg.mesh()
    grid = point_to_grid(features, tri, gx, gy, fill_value=0.0)
    mean = normaliser.feature_mean.astype(np.float32).reshape(-1, 1, 1)
    std = normaliser.feature_std.astype(np.float32).reshape(-1, 1, 1)
    return (grid - mean) / std
