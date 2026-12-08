#!/usr/bin/env python3
"""Drawing primitives for model diagrams in the style of Ham et al.'s Nature papers.

Data enter as stacked, slanted map slabs (real fields, filled contours, coastlines); network modules are 3-D blocks
whose front face carries the module color, with a lighter top and a darker side; arrows run left to right.
All coordinates are millimeters on an axes that spans the figure (see `canvas`).
"""
from __future__ import annotations

import numpy as np
import matplotlib.colors as mcolors
from matplotlib.patches import FancyArrowPatch, Polygon, Circle

SKEW = 0.55          # horizontal shift of a slab's top edge per unit height (the slant)


def canvas(fig, w_mm: float, h_mm: float):
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, w_mm); ax.set_ylim(0, h_mm); ax.set_aspect("equal"); ax.axis("off")
    return ax


def shade(color, f: float):
    """f > 0 mixes toward white, f < 0 toward black."""
    c = np.array(mcolors.to_rgb(color))
    return tuple(c + (1 - c) * f) if f >= 0 else tuple(c * (1 + f))


_COAST = None


def _coastlines():
    global _COAST
    if _COAST is None:
        import cartopy.io.shapereader as shp
        path = shp.natural_earth(resolution="110m", category="physical", name="coastline")
        lines = []
        for g in shp.Reader(path).geometries():
            for ln in getattr(g, "geoms", [g]):
                xy = np.asarray(ln.coords)
                lon = np.mod(xy[:, 0], 360.0); lat = xy[:, 1]
                cut = np.where(np.abs(np.diff(lon)) > 180)[0] + 1
                for a, b in zip(np.split(lon, cut), np.split(lat, cut)):
                    if a.size > 1:
                        lines.append((a, b))
        _COAST = lines
    return _COAST


def slab(ax, x, y, w, h, field, lon, lat, *, cmap="RdBu_r", vmin=None, vmax=None, n=12, coast=True,
         edge="0.25", lw=0.35, skew=SKEW, z=3, alpha=1.0):
    """A slanted map slab: lower-left corner (x, y), width w, height h (mm). field is (lat, lon), lon in [0, 360)."""
    f = np.asarray(field, float)
    lon = np.asarray(lon, float); lat = np.asarray(lat, float)
    f = np.concatenate([f, f[:, :1]], axis=1); lonc = np.concatenate([lon, [lon[0] + 360.0]])
    if vmin is None or vmax is None:
        lo, hi = np.percentile(f, [2, 98]); vmin = lo if vmin is None else vmin; vmax = hi if vmax is None else vmax
    U, V = np.meshgrid(lonc / 360.0, (lat + 90.0) / 180.0)
    X = x + U * w + V * h * skew; Y = y + V * h
    ax.contourf(X, Y, np.clip(f, vmin, vmax), levels=np.linspace(vmin, vmax, n + 1), cmap=cmap, zorder=z, alpha=alpha,
                antialiased=True)
    if coast:
        for a, b in _coastlines():
            u, v = a / 360.0, (b + 90.0) / 180.0
            ax.plot(x + u * w + v * h * skew, y + v * h, color="0.1", lw=0.18, zorder=z + 0.1, alpha=0.8 * alpha,
                    solid_capstyle="round")
    ax.add_patch(Polygon([(x, y), (x + w, y), (x + w + h * skew, y + h), (x + h * skew, y + h)], closed=True,
                         fill=False, ec=edge, lw=lw, zorder=z + 0.2))
    return (x, y, w, h)


def blank_slab(ax, x, y, w, h, *, fc="0.92", edge="0.4", lw=0.35, skew=SKEW, z=2):
    ax.add_patch(Polygon([(x, y), (x + w, y), (x + w + h * skew, y + h), (x + h * skew, y + h)], closed=True,
                         fc=fc, ec=edge, lw=lw, zorder=z))


def noise_slab(ax, x, y, w, h, *, seed=0, skew=SKEW, z=3, ny=24, nx=48):
    r = np.random.default_rng(seed).standard_normal((ny, nx))
    U, V = np.meshgrid(np.linspace(0, 1, nx + 1), np.linspace(0, 1, ny + 1))
    X = x + U * w + V * h * skew; Y = y + V * h
    ax.pcolormesh(X, Y, r, cmap="Greys", vmin=-2.5, vmax=2.5, zorder=z, rasterized=True, shading="flat")
    ax.add_patch(Polygon([(x, y), (x + w, y), (x + w + h * skew, y + h), (x + h * skew, y + h)], closed=True,
                         fill=False, ec="0.25", lw=0.35, zorder=z + 0.2))


def slab_center(x, y, w, h, skew=SKEW):
    return (x + w / 2 + h * skew / 2, y + h / 2)


def cuboid(ax, x, y, w, h, d, color, *, ec=None, lw=0.4, z=4, angle=35.0, alpha=1.0):
    """3-D block: front face (x, y, w, h) in `color`, top face lighter, right face darker, depth d at `angle` degrees."""
    ec = ec if ec is not None else shade(color, -0.35)
    dx, dy = d * np.cos(np.deg2rad(angle)), d * np.sin(np.deg2rad(angle))
    front = [(x, y), (x + w, y), (x + w, y + h), (x, y + h)]
    top = [(x, y + h), (x + w, y + h), (x + w + dx, y + h + dy), (x + dx, y + h + dy)]
    side = [(x + w, y), (x + w + dx, y + dy), (x + w + dx, y + h + dy), (x + w, y + h)]
    for pts, f in ((side, -0.18), (top, 0.35), (front, 0.0)):
        ax.add_patch(Polygon(pts, closed=True, fc=shade(color, f), ec=ec, lw=lw, zorder=z, alpha=alpha, joinstyle="round"))
    return (x, y, w, h, dx, dy)


def arrow(ax, p0, p1, *, color="0.3", lw=0.6, ms=5.0, z=6, ls="-", style="-|>", conn=None):
    a = FancyArrowPatch(p0, p1, arrowstyle=style, mutation_scale=ms, lw=lw, color=color, ls=ls, zorder=z,
                        shrinkA=0, shrinkB=0, connectionstyle=conn or "arc3,rad=0")
    ax.add_patch(a)
    return a


def path(ax, pts, *, color="0.3", lw=0.6, ms=5.0, z=6, ls="-", head=True):
    """Polyline through pts (mm) with an arrowhead on the last segment."""
    if len(pts) > 2 or not head:
        seg = pts[:-1] if head else pts
        ax.plot([q[0] for q in seg], [q[1] for q in seg], color=color, lw=lw, ls=ls, zorder=z,
                solid_capstyle="butt", solid_joinstyle="miter")
    if head:
        arrow(ax, pts[-2], pts[-1], color=color, lw=lw, ms=ms, z=z, ls=ls)


def plus(ax, x, y, r=2.2, *, z=7):
    ax.add_patch(Circle((x, y), r, fc="white", ec="0.15", lw=0.5, zorder=z))
    ax.plot([x - r * 0.55, x + r * 0.55], [y, y], color="0.15", lw=0.6, zorder=z + 1)
    ax.plot([x, x], [y - r * 0.55, y + r * 0.55], color="0.15", lw=0.6, zorder=z + 1)


def region(ax, x, y, w, h, color, *, alpha=0.10, z=0.5, r=2.5):
    """Light rounded background that groups the modules of one component."""
    from matplotlib.patches import FancyBboxPatch
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={r}", fc=shade(color, 0.85),
                                ec=shade(color, 0.3), lw=0.5, zorder=z))
