from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Tuple, Literal

import numpy as np
from matplotlib import pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter

# Reuse user's palette module if present
try:
    from palette import lineage_rgb_from_address
except Exception:  # pragma: no cover
    lineage_rgb_from_address = None


# -----------------------------
# Geometry primitives (your existing approach)
# -----------------------------

def orthonormalize(a: np.ndarray, b: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Return an orthonormal basis spanning a and b."""
    ao = a / (np.linalg.norm(a) + 1e-12)
    b_proj = b - np.dot(b, ao) * ao
    bo = b_proj / (np.linalg.norm(b_proj) + 1e-12)
    return ao, bo


def rotate_plane_4d(
    o: np.ndarray,
    a: np.ndarray,
    b: np.ndarray,
    u: np.ndarray,
    v: np.ndarray,
    angle_deg: float,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Rotate the plane (a,b) around the plane (u,v) by angle (degrees)."""
    uo, vo = orthonormalize(u, v)
    theta = np.deg2rad(angle_deg)
    c, s = np.cos(theta), np.sin(theta)

    def rot_vec(x: np.ndarray) -> np.ndarray:
        alpha = float(np.dot(x, uo))
        beta = float(np.dot(x, vo))
        plane = (alpha * c - beta * s) * uo + (alpha * s + beta * c) * vo
        ortho = x - alpha * uo - beta * vo
        return ortho + plane

    return rot_vec(o), rot_vec(a), rot_vec(b)


# -----------------------------
# "DASHI-like" 4D kernel (odd + contractive)  -- keeps A=4D
# -----------------------------

def K4(x: np.ndarray, beta: float = 0.9) -> np.ndarray:
    """
    Contractive, involution-respecting kernel in R^4.

    - odd: K(-x) = -K(x)
    - contractive: tanh has slope < 1
    - mild mixing to create nontrivial geometry
    """
    M = np.array(
        [
            [0.60, 0.15, 0.10, 0.05],
            [0.10, 0.60, 0.15, 0.05],
            [0.10, 0.15, 0.60, 0.05],
            [0.20, 0.10, 0.10, 0.60],
        ],
        dtype=np.float32,
    )
    y = x @ M.T
    return np.tanh(beta * y)


# -----------------------------
# Rendering: 4D points -> 2D plane -> rasterize
# -----------------------------

PaletteName = Literal["gray", "p_adic", "sign"]


def _sign_color(s: np.ndarray) -> np.ndarray:
    """
    Map a scalar sign score to RGB:
      > +eps  -> green
      < -eps  -> red
      else    -> grey
    """
    eps = 0.10
    rgb = np.zeros((len(s), 3), dtype=np.float32)
    rgb[:] = np.array([0.6, 0.6, 0.6], dtype=np.float32)  # grey
    rgb[s > eps] = np.array([0.10, 0.75, 0.20], dtype=np.float32)  # green
    rgb[s < -eps] = np.array([0.85, 0.15, 0.15], dtype=np.float32)  # red
    return rgb


def _index_to_addr(i: int, base: int) -> str:
    # base-p integer string address
    if i == 0:
        return "0"
    digs = []
    n = i
    while n:
        digs.append(str(n % base))
        n //= base
    return "".join(reversed(digs))


def point_colors(
    X: np.ndarray,
    palette: PaletteName,
    base: int,
) -> np.ndarray:
    """
    Produce per-point RGB.
    - gray: intensity by radius
    - p_adic: hue by lineage address (index) (uses palette.py if available)
    - sign: +/-/0 by (x0+x1+x2) score (3-lens intuition)
    """
    if palette == "sign":
        score = X[:, 0] + X[:, 1] + X[:, 2]
        return _sign_color(score)

    if palette == "p_adic" and lineage_rgb_from_address is not None:
        rgbs = np.zeros((len(X), 3), dtype=np.float32)
        for i in range(len(X)):
            addr = _index_to_addr(i, base=base)
            r, g, b = lineage_rgb_from_address(addr, base=base)
            rgbs[i] = (r, g, b)
        return rgbs

    # fallback: grayscale by radius
    rad = np.linalg.norm(X, axis=1)
    rad = rad / (rad.max() + 1e-9)
    return np.stack([rad, rad, rad], axis=1).astype(np.float32)


def rasterize(
    coords_2d: np.ndarray,
    rgb_pts: np.ndarray,
    res: int,
    extent: float,
    beta: float,
) -> np.ndarray:
    """
    Simple splat rasterizer:
      - map coords to pixels
      - accumulate rgb + density
      - composite with density^beta alpha
    """
    H = W = int(res)
    img_rgb = np.zeros((H, W, 3), dtype=np.float32)
    dens = np.zeros((H, W), dtype=np.float32)

    # Map to pixel indices
    x = coords_2d[:, 0]
    y = coords_2d[:, 1]
    # normalize: [-extent, extent] -> [0, W-1]
    ix = ((x / extent) * 0.5 + 0.5) * (W - 1)
    iy = ((y / extent) * 0.5 + 0.5) * (H - 1)
    ix = ix.astype(np.int32)
    iy = iy.astype(np.int32)

    m = (ix >= 0) & (ix < W) & (iy >= 0) & (iy < H)
    ix = ix[m]
    iy = iy[m]
    rgb = rgb_pts[m]

    # Accumulate
    for px, py, c in zip(ix, iy, rgb):
        dens[py, px] += 1.0
        img_rgb[py, px] += c

    if dens.max() > 0:
        img_rgb = img_rgb / (dens[..., None] + 1e-9)

    # alpha from density
    dens_norm = dens / (dens.max() + 1e-9)
    alpha = np.power(dens_norm, beta)

    bg = np.ones_like(img_rgb)
    out = img_rgb * alpha[..., None] + bg * (1.0 - alpha[..., None])
    return np.clip(out, 0.0, 1.0)


# -----------------------------
# Intrinsic plane selection (THIS is the key update vs unintuitive slices)
# -----------------------------

def intrinsic_frame(X: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Choose an intrinsic orthonormal frame in R^4 from the data itself.

    - e0,e1: first two PCA directions -> *slice plane*
    - e2,e3: remaining directions -> *rotation anchor plane*
    """
    Xc = X - X.mean(axis=0, keepdims=True)
    cov = (Xc.T @ Xc) / max(1, (len(Xc) - 1))
    w, V = np.linalg.eigh(cov)  # ascending eigenvalues
    V = V[:, np.argsort(w)[::-1]]  # descending
    e0 = V[:, 0].astype(np.float32)
    e1 = V[:, 1].astype(np.float32)
    e2 = V[:, 2].astype(np.float32)
    e3 = V[:, 3].astype(np.float32)
    # Orthonormalize to be safe
    e0, e1 = orthonormalize(e0, e1)
    e2, e3 = orthonormalize(e2, e3)
    return e0, e1, e2, e3


def project_to_plane(X: np.ndarray, o: np.ndarray, a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """
    Project 4D points onto coordinates (u,v) in the plane spanned by (a,b) through origin o.
    """
    # Ensure a,b orthonormal basis
    ao, bo = orthonormalize(a, b)
    Y = X - o[None, :]
    u = Y @ ao
    v = Y @ bo
    return np.stack([u, v], axis=1).astype(np.float32)


# -----------------------------
# Main: update YOUR pipeline, do not replace it
# -----------------------------

def main(
    output_dir: str | Path,
    *,
    res: int = 320,
    samples: int = 12000,
    frames: int = 90,
    extent: float = 2.0,
    beta_alpha: float = 1.6,
    palette: PaletteName = "p_adic",
    base: int = 3,
    mode: Literal["rotate", "orbit"] = "rotate",
    kernel_steps_per_frame: int = 1,
    seed: int = 0,
) -> Dict[str, Any]:
    """
    Produces outputs in output_dir:
      - orbit.gif  (mode=orbit)
      - rotate.gif (mode=rotate)
      - last.png   (final frame)
    """
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(seed)

    # Sample 4D cloud (A=4D)
    X = rng.uniform(-1.0, 1.0, size=(samples, 4)).astype(np.float32)

    # Choose intrinsic plane from YOUR data (fixes unintuitive outcomes)
    e0, e1, e2, e3 = intrinsic_frame(X)
    o = X.mean(axis=0).astype(np.float32)
    a = e0.copy()
    b = e1.copy()
    u = e2.copy()
    v = e3.copy()

    # Precompute per-point RGB (stable across frames) for p-adic/lineage feel
    rgb_pts = point_colors(X, palette=palette, base=base)

    # For orbit mode, we need colors tied to initial lineage; keep rgb_pts fixed.
    # (If you want depth-to-convergence mapped into saturation later, we can add it.)

    # Prepare animation
    fig, ax = plt.subplots(figsize=(6, 6), dpi=120)
    ax.set_axis_off()
    im = ax.imshow(np.ones((res, res, 3), dtype=np.float32))

    def render_frame(frame_idx: int) -> np.ndarray:
        nonlocal X, o, a, b

        if mode == "orbit":
            # Dynamics: move the cloud itself (what you called "orbit")
            for _ in range(max(1, kernel_steps_per_frame)):
                X = K4(X)
            o = X.mean(axis=0).astype(np.float32)

        # Geometry: rotate the slice plane in the *intrinsic anchor plane* (u,v)
        angle = 360.0 * (frame_idx / max(1, frames - 1))
        o_r, a_r, b_r = rotate_plane_4d(o, a, b, u, v, angle_deg=angle)

        # Project and rasterize
        coords_2d = project_to_plane(X, o=o_r, a=a_r, b=b_r)
        img = rasterize(coords_2d, rgb_pts, res=res, extent=extent, beta=beta_alpha)
        return img

    def update(frame_idx: int):
        img = render_frame(frame_idx)
        im.set_data(img)
        return (im,)

    ani = FuncAnimation(fig, update, frames=frames, interval=60, blit=True)

    gif_name = "orbit.gif" if mode == "orbit" else "rotate.gif"
    gif_path = out_dir / gif_name
    ani.save(gif_path, writer=PillowWriter(fps=20))

    # Save last frame as PNG
    last = render_frame(frames - 1)
    last_path = out_dir / "last.png"
    plt.imsave(last_path, last)

    plt.close(fig)
    return {"paths": {"gif": str(gif_path), "last": str(last_path)}, "mode": mode}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output_dir", type=str, default="examples_updated")
    parser.add_argument("--mode", type=str, choices=["rotate", "orbit"], default="rotate")
    parser.add_argument("--res", type=int, default=320)
    parser.add_argument("--samples", type=int, default=12000)
    parser.add_argument("--frames", type=int, default=90)
    parser.add_argument("--extent", type=float, default=2.0)
    parser.add_argument("--beta_alpha", type=float, default=1.6)
    parser.add_argument("--palette", type=str, choices=["gray", "p_adic", "sign"], default="p_adic")
    parser.add_argument("--base", type=int, default=3)
    parser.add_argument("--kernel_steps_per_frame", type=int, default=1)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    main(
        args.output_dir,
        res=args.res,
        samples=args.samples,
        frames=args.frames,
        extent=args.extent,
        beta_alpha=args.beta_alpha,
        palette=args.palette,
        base=args.base,
        mode=args.mode,
        kernel_steps_per_frame=args.kernel_steps_per_frame,
        seed=args.seed,
    )
