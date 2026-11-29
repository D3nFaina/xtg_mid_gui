"""Reference-run images kept only around the ROIs.

The reference run used to keep every per-train image (2 Jungfraus x 2400 trains = 10 GB).
Only the pixels inside and near the ROIs are needed to recompute the per-train ROI
numbers while a ROI is dragged, so the reference run keeps, per detector:

* the mean image over all its trains (full size, for the image pane and ROI placement),
* per train, the pixels of a few boxes: each ROI's bounding box plus ``MARGIN`` pixels,
  overlapping boxes merged.

:class:`CropStack` stands in for the (n, ny, nx) image stack: ``stack[:, ys, xs]`` works
for any region inside one box, and raises :class:`OutsideCrop` otherwise (the GUI then
reads the run again with boxes around the new ROI positions).  Every train is kept.
"""
from __future__ import annotations

import numpy as np

from .analysis import roi_crop

MARGIN = 32                      # pixels kept around each ROI: room to drag it without a re-read


class OutsideCrop(LookupError):
    """The region asked for is not inside the kept boxes."""


def _pixel_geom(g, shape):
    """Pixel geometry (cx, cy, rx, ry, angle[, kind]); a 4-tuple (fr, fc, hr, hc) is a default
    ROI given as fractions of the image (rois.DEFAULT_ROIS)."""
    if len(g) == 4:
        fr, fc, hr, hc = g
        ny, nx = shape
        return (fc * nx, fr * ny, hc * nx, hr * ny, 0.0)
    return g


def boxes_for(shape, geoms, margin=None):
    """[(y0, y1, x0, x1)] covering each ROI + margin, overlapping boxes merged."""
    ny, nx = shape
    margin = MARGIN if margin is None else margin
    boxes = []
    for g in geoms:
        ys, xs, m = roi_crop(shape, _pixel_geom(g, shape))
        if not m.size:
            continue
        boxes.append([max(0, ys.start - margin), min(ny, ys.stop + margin),
                      max(0, xs.start - margin), min(nx, xs.stop + margin)])
    merged = True
    while merged:                                     # merge until no two boxes overlap
        merged = False
        for i in range(len(boxes)):
            for j in range(i + 1, len(boxes)):
                a, b = boxes[i], boxes[j]
                if a[0] < b[1] and b[0] < a[1] and a[2] < b[3] and b[2] < a[3]:
                    boxes[i] = [min(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), max(a[3], b[3])]
                    del boxes[j]
                    merged = True
                    break
            if merged:
                break
    return [tuple(b) for b in sorted(boxes)]


class CropStack:
    """(n, ny, nx) image stack of which only some boxes are kept (see the module doc)."""
    ndim = 3
    dtype = np.dtype(np.float32)

    def __init__(self, shape, boxes, data, mean):
        self.full_shape = tuple(shape)
        self.boxes = list(boxes)
        self.data = list(data)                        # one (n, y1-y0, x1-x0) array per box
        self.mean = mean                              # (ny, nx) mean over the run's trains
        self.n = len(self.data[0]) if self.data else 0

    @property
    def shape(self):
        return (self.n,) + self.full_shape

    def __len__(self):
        return self.n

    @property
    def nbytes(self):
        return int(sum(a.nbytes for a in self.data) + (0 if self.mean is None else self.mean.nbytes))

    def covers(self, ys, xs):
        return self._box(ys, xs) is not None

    def _box(self, ys, xs):
        y0, y1, x0, x1 = ys.start or 0, ys.stop, xs.start or 0, xs.stop
        if y1 is None or x1 is None:
            return None
        for i, (b0, b1, c0, c1) in enumerate(self.boxes):
            if b0 <= y0 and y1 <= b1 and c0 <= x0 and x1 <= c1:
                return i
        return None

    def __getitem__(self, key):
        if not isinstance(key, tuple):                # trains only: a CropStack of those trains
            return CropStack(self.full_shape, self.boxes, [a[key] for a in self.data], self.mean)
        if len(key) != 3 or not all(isinstance(k, slice) for k in key[1:]):
            raise TypeError("CropStack: use stack[trains] or stack[trains, row slice, col slice]")
        k0, ys, xs = key
        if (ys.stop or 0) <= (ys.start or 0) or (xs.stop or 0) <= (xs.start or 0):
            return np.empty((len(np.arange(self.n)[k0]), 0, 0), np.float32)
        i = self._box(ys, xs)
        if i is None:
            raise OutsideCrop(f"rows {ys.start}:{ys.stop}, cols {xs.start}:{xs.stop} not kept")
        b0, _, c0, _ = self.boxes[i]
        return self.data[i][k0, ys.start - b0:ys.stop - b0, xs.start - c0:xs.stop - c0]

    def train_mean(self):
        """(ny, nx) mean over these trains inside the boxes, NaN elsewhere."""
        out = np.full(self.full_shape, np.nan, np.float32)
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            for (b0, b1, c0, c1), a in zip(self.boxes, self.data):
                if len(a):
                    out[b0:b1, c0:c1] = np.nanmean(a, axis=0)
        return out


class CropBuilder:
    """Collects chunks of per-train images into a CropStack, without keeping the full images."""

    def __init__(self, geoms, margin=None):
        self.geoms, self.margin = list(geoms), margin
        self.boxes = None
        self.parts, self.t = [], []
        self._s = self._c = None

    def add(self, tids, imgs):
        imgs = np.asarray(imgs, np.float32)
        if self.boxes is None:
            self.boxes = boxes_for(imgs.shape[1:], self.geoms, self.margin)
        fin = np.isfinite(imgs)
        s = np.where(fin, imgs, 0).sum(axis=0, dtype=np.float64)
        c = fin.sum(axis=0)
        self._s = s if self._s is None else self._s + s
        self._c = c if self._c is None else self._c + c
        self.t.append(np.asarray(tids))
        self.parts.append([imgs[:, b0:b1, c0:c1].copy() for b0, b1, c0, c1 in self.boxes])

    def finish(self):
        """(trainIds, CropStack)."""
        t = np.concatenate(self.t) if self.t else np.array([], np.uint64)
        if self.boxes is None:
            return t, CropStack((0, 0), [], [], np.zeros((0, 0), np.float32))
        with np.errstate(invalid="ignore", divide="ignore"):
            mean = np.where(self._c > 0, self._s / np.maximum(self._c, 1), np.nan).astype(np.float32)
        shape = mean.shape
        data = [np.concatenate([p[i] for p in self.parts]) for i in range(len(self.boxes))]
        return t, CropStack(shape, self.boxes, data, mean)


def crop_stack(images, geoms, margin=None):
    """Full (n, ny, nx) stack -> CropStack (simulation and tests)."""
    b = CropBuilder(geoms, margin)
    if len(images):
        b.add(np.arange(len(images)), images)
    return b.finish()[1]
