"""TerrainSource: the terrain a terrain task runs on, and its geometry.

A source is a grid of tiles, one row per terrain type and one tile per level. It provides

  geometry()                 the boxes and heightfields of the simulator build (Geometry), with the sensor scene
  heights(xy)                the top surface z below world points (JAX; any device), for sensing and rewards
  spawn(typ, level, key)     a spawn point (world x, y, ground z) and heading on a tile
  types, levels, origin      the type names, the number of levels and the tiles' local origins
  params                     the level parameter of each tile (ntype, nlevel)

and the lane facts of its tiles (spawn_x, finish_x, half_width: local coordinates along +x). Sources register by name
(register_source) and the task's config selects one (task.source).
"""

from dataclasses import dataclass, field

import numpy as np

EYE = (1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0)


def box_row(x0, x1, y0, y1, z0, z1):
    """An axis-aligned box [x0, x1] x [y0, y1] x [z0, z1] as a geometry row (position 3, rotation 9 row major, half
    sizes 3)."""
    return [0.5 * (x0 + x1), 0.5 * (y0 + y1), 0.5 * (z0 + z1), *EYE, 0.5 * (x1 - x0), 0.5 * (y1 - y0), 0.5 * (z1 - z0)]


@dataclass
class Geometry:
    """Static terrain geometry in world coordinates.

    boxes (nbox, 15): collision boxes, position 3, rotation 9 (row major), half sizes 3.
    hf_head (nhf, 16), hf_int (nhf, 4), hf_data: heightfields as MuJoCo stores them (position 3, rotation 9, size 4 =
      x radius, y radius, z top scale, z base; nrow, ncol, data address, 0; normalised heights in [0, 1]).
    box_tile (nbox, 2): the (type row, level) a box belongs to (-1 rows: outside the grid).
    box_class (nbox,): a material class id per box for sensors that report one (0: default).
    sensor_hide (nbox,): collision boxes that sensors do not see.
    visual_boxes (nvis, 15), visual_class (nvis,): boxes that sensors see and the robot does not collide with.
    The sensor scene is the collision boxes not hidden, the visual boxes and the heightfields."""
    boxes: np.ndarray
    hf_head: np.ndarray = field(default_factory=lambda: np.zeros((0, 16)))
    hf_int: np.ndarray = field(default_factory=lambda: np.zeros((0, 4), np.int64))
    hf_data: np.ndarray = field(default_factory=lambda: np.zeros(0))
    box_tile: np.ndarray = None
    box_class: np.ndarray = None
    sensor_hide: np.ndarray = None
    visual_boxes: np.ndarray = field(default_factory=lambda: np.zeros((0, 15)))
    visual_class: np.ndarray = None

    def __post_init__(self):
        self.boxes = np.asarray(self.boxes, np.float64).reshape(-1, 15)
        self.hf_head = np.asarray(self.hf_head, np.float64).reshape(-1, 16)
        self.hf_int = np.asarray(self.hf_int, np.int64).reshape(-1, 4)
        self.hf_data = np.asarray(self.hf_data, np.float64).reshape(-1)
        self.visual_boxes = np.asarray(self.visual_boxes, np.float64).reshape(-1, 15)
        nb, nv = len(self.boxes), len(self.visual_boxes)
        self.box_tile = (np.full((nb, 2), -1, np.int64) if self.box_tile is None
                         else np.asarray(self.box_tile, np.int64).reshape(nb, 2))
        self.box_class = np.zeros(nb, np.int32) if self.box_class is None else np.asarray(self.box_class, np.int32)
        self.sensor_hide = np.zeros(nb, bool) if self.sensor_hide is None else np.asarray(self.sensor_hide, bool)
        self.visual_class = np.zeros(nv, np.int32) if self.visual_class is None else np.asarray(self.visual_class,
                                                                                               np.int32)

    @property
    def sensor_differs(self):
        """True when the sensor scene is not the collision scene."""
        return bool(len(self.visual_boxes) or self.sensor_hide.any())

    def sensor_boxes(self):
        """(boxes, class ids) of the sensor scene."""
        keep = ~self.sensor_hide
        return (np.concatenate([self.boxes[keep], self.visual_boxes]),
                np.concatenate([self.box_class[keep], self.visual_class]))

    def engine_terrain(self, sensor=False):
        """The collision scene (or with sensor=True the sensor scene) as a nablaengine.contact.terrain.Terrain."""
        from nablaengine.contact.terrain import Terrain
        boxes = self.sensor_boxes()[0] if sensor else self.boxes
        return Terrain(boxes=np.asarray(boxes, np.float64), hf_head=self.hf_head, hf_int=self.hf_int,
                       hf_data=self.hf_data)

    def hfield(self, j):
        """(heights (nrow, ncol) world z, x coordinates (ncol,), y coordinates (nrow,)) of heightfield j."""
        h = self.hf_head[j]
        nrow, ncol, adr = (int(v) for v in self.hf_int[j][:3])
        z = h[2] + h[14] * self.hf_data[adr:adr + nrow * ncol].reshape(nrow, ncol)
        return z, h[0] + np.linspace(-h[12], h[12], ncol), h[1] + np.linspace(-h[13], h[13], nrow)

    def height_np(self, x, y, floor=-10.0, sensor=True):
        """The top surface z at world points (x, y) (NumPy; boxes with a vertical z axis): the highest box top or
        heightfield value there (bilinear between samples), `floor` where there is no terrain."""
        x, y = np.asarray(x, np.float64), np.asarray(y, np.float64)
        z = np.full(x.shape, floor)
        b = self.sensor_boxes()[0] if sensor else self.boxes
        for c in b:
            R = c[3:12].reshape(3, 3)
            lx = R[0, 0] * (x - c[0]) + R[1, 0] * (y - c[1])
            ly = R[0, 1] * (x - c[0]) + R[1, 1] * (y - c[1])
            inside = (np.abs(lx) <= c[12]) & (np.abs(ly) <= c[13])
            z = np.where(inside, np.maximum(z, c[2] + c[14]), z)
        for j in range(len(self.hf_head)):
            hz, xs, ys = self.hfield(j)
            inside = (x >= xs[0]) & (x <= xs[-1]) & (y >= ys[0]) & (y <= ys[-1])
            fx = np.clip((x - xs[0]) / (xs[1] - xs[0]), 0, len(xs) - 1 - 1e-9)
            fy = np.clip((y - ys[0]) / (ys[1] - ys[0]), 0, len(ys) - 1 - 1e-9)
            ix, iy = fx.astype(np.int64), fy.astype(np.int64)
            tx, ty = fx - ix, fy - iy
            v = ((1 - ty) * ((1 - tx) * hz[iy, ix] + tx * hz[iy, ix + 1])
                 + ty * ((1 - tx) * hz[iy + 1, ix] + tx * hz[iy + 1, ix + 1]))
            z = np.where(inside, np.maximum(z, v), z)
        return z


def heights_jax(geom, xy, floor=-4.0):
    """(z (M,), slope (M, 2)) of the sensor scene's top surface below world points xy (M, 2), in JAX: the highest box
    top (boxes must have a vertical z axis; slope 0 on a top) or heightfield value (bilinear, with its slope),
    `floor` where there is no terrain. No gradient (callers add their own rule)."""
    import jax
    import jax.numpy as jnp
    xy = jax.lax.stop_gradient(xy)
    boxes, _ = geom.sensor_boxes()
    z = jnp.full(xy.shape[:1], floor, xy.dtype)
    slope = jnp.zeros_like(xy)
    if len(boxes):
        b = jnp.asarray(boxes, jnp.float32)
        dx, dy = xy[:, None, 0] - b[None, :, 0], xy[:, None, 1] - b[None, :, 1]
        lx = b[None, :, 3] * dx + b[None, :, 6] * dy
        ly = b[None, :, 4] * dx + b[None, :, 7] * dy
        inside = (jnp.abs(lx) <= b[None, :, 12]) & (jnp.abs(ly) <= b[None, :, 13])
        top = jnp.where(inside, b[None, :, 2] + b[None, :, 14], floor)
        z = jnp.maximum(z, jnp.max(top, -1))
    for j in range(len(geom.hf_head)):
        hz, xs, ys = geom.hfield(j)
        hzj = jnp.asarray(hz, jnp.float32)
        x0, y0 = float(xs[0]), float(ys[0])
        sx, sy = float(xs[1] - xs[0]), float(ys[1] - ys[0])
        inside = (xy[:, 0] >= xs[0]) & (xy[:, 0] <= xs[-1]) & (xy[:, 1] >= ys[0]) & (xy[:, 1] <= ys[-1])
        fx = jnp.clip((xy[:, 0] - x0) / sx, 0, len(xs) - 1 - 1e-6)
        fy = jnp.clip((xy[:, 1] - y0) / sy, 0, len(ys) - 1 - 1e-6)
        ix, iy = jnp.floor(fx).astype(jnp.int32), jnp.floor(fy).astype(jnp.int32)
        tx, ty = fx - ix, fy - iy
        a, b_, c, d = hzj[iy, ix], hzj[iy, ix + 1], hzj[iy + 1, ix], hzj[iy + 1, ix + 1]
        v = (1 - ty) * ((1 - tx) * a + tx * b_) + ty * ((1 - tx) * c + tx * d)
        gx = ((1 - ty) * (b_ - a) + ty * (d - c)) / sx
        gy = ((1 - tx) * (c - a) + tx * (d - b_)) / sy
        higher = inside & (v >= z)
        z = jnp.where(higher, v, z)
        slope = jnp.where(higher[:, None], jnp.stack([gx, gy], -1), slope)
    return z, slope


class TerrainSource:
    """Base class of terrain sources. Subclasses set types, levels, origin (ntype, nlevel, 3), params (ntype, nlevel),
    the lane facts (spawn_x, finish_x, half_width, tile_length) and implement geometry()."""
    types: tuple = ()
    levels: int = 1
    origin: np.ndarray = None
    params: np.ndarray = None
    spawn_x: float = 0.0
    finish_x: float = 1.0
    half_width: float = 1.0
    tile_length: float = 1.0
    nursery: np.ndarray = None      # (3,) origin of a flat tile outside the grid (start poses are settled there)

    def geometry(self) -> Geometry:
        raise NotImplementedError

    def heights(self, xy):
        """(z (M,), slope (M, 2)) of the top surface below world points xy (M, 2) (JAX, no gradient)."""
        if not hasattr(self, "_geom"):
            self._geom = self.geometry()
        return heights_jax(self._geom, xy)

    def spawn(self, typ, level, key):
        """(point (3,), yaw ()) of an episode start on tile (typ, level), traced: the lane's start (local x =
        spawn_x, y = 0) on the ground (z = 0) heading along +x."""
        import jax.numpy as jnp
        o = jnp.asarray(self.origin, jnp.float32)[typ, level]
        return o + jnp.asarray([self.spawn_x, 0.0, 0.0], jnp.float32), jnp.float32(0.0)

    def describe(self):
        return {t: [round(float(v), 4) for v in self.params[i]] for i, t in enumerate(self.types)}
