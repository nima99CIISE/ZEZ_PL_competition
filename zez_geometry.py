"""Exact disc geometry for the Dutch calibration.

City: disc of radius Rbar centred at the origin, uniform demand.
Zone: concentric disc of radius R.  Depot i: at distance rho_i > Rbar
from the centre (placed on the positive x-axis without loss of
generality).  All means are area-weighted Euclidean distances, computed
by midpoint quadrature on a polar grid (n x n cells; n = 400 gives
absolute errors below 1e-5 km, checked against the closed-form series
in `series_disc`).

Functions
---------
mean_disc(rho, R)        mean distance depot -> uniform point of disc(R)
mean_annulus(rho, R, Rb) mean straight-line distance depot -> annulus
mean_annulus_avoid(...)  mean shortest path depot -> annulus avoiding
                         the open zone disc (tangent-arc-tangent)
mean_inzone_leg(rho, R)  mean length of the part of the straight stem
                         that lies inside the zone, for in-zone points
n_hubs_min(R, rho_b)     minimum number of equally spaced boundary hubs
                         such that every in-zone point is within rho_b
mean_bike_stem(R, N)     mean distance point -> nearest of N boundary hubs
mean_feeder(rho, R, N)   mean depot -> hub distance, hub ring oriented
                         with one hub at the boundary point nearest the
                         depot, equal weights (equal sectors)
"""
import numpy as np
from functools import lru_cache

_N = 400

def _polar(R0, R1, n=_N):
    r = R0 + (np.arange(n) + 0.5) / n * (R1 - R0)
    th = (np.arange(n) + 0.5) / n * 2 * np.pi
    RR, TH = np.meshgrid(r, th)
    return RR, TH

@lru_cache(maxsize=None)
def mean_disc(rho, R):
    if R <= 1e-12:
        return float(rho)
    RR, TH = _polar(0.0, R)
    d = np.sqrt(rho**2 + RR**2 - 2 * rho * RR * np.cos(TH))
    return float((d * RR).sum() / RR.sum())

def series_disc(rho, R):
    """Series for rho > R: rho*(1 + x/8 + x^2/192 + ...), x=(R/rho)^2."""
    x = (R / rho) ** 2
    return rho * (1 + x / 8 + x**2 / 192 + x**3 / 1024)

@lru_cache(maxsize=None)
def mean_annulus(rho, R, Rb):
    if R >= Rb - 1e-12:
        return mean_disc(rho, Rb)
    return (Rb**2 * mean_disc(rho, Rb) - R**2 * mean_disc(rho, R)) / (Rb**2 - R**2)

@lru_cache(maxsize=None)
def mean_annulus_avoid(rho, R, Rb):
    """Shortest path from the depot to annulus points that does not
    enter the open disc of radius R (diesel through-traffic excluded)."""
    if R <= 1e-12:
        return mean_disc(rho, Rb)
    if R >= Rb - 1e-12:
        return mean_annulus_avoid(rho, Rb - 1e-6, Rb)
    RR, TH = _polar(R, Rb)
    x, y = RR * np.cos(TH), RR * np.sin(TH)
    straight = np.sqrt((x - rho) ** 2 + y**2)
    # closest approach of segment depot->x to the origin
    dx, dy = x - rho, y
    t = np.clip(-(rho * dx) / (dx**2 + dy**2), 0.0, 1.0)
    cx, cy = rho + t * dx, t * dy
    blocked = (cx**2 + cy**2) < R**2 - 1e-12
    ang = np.abs(np.arctan2(y, x))                 # angle between depot and x
    arc = ang - np.arccos(R / rho) - np.arccos(np.clip(R / RR, -1, 1))
    wrap = np.sqrt(rho**2 - R**2) + np.sqrt(np.maximum(RR**2 - R**2, 0)) \
        + R * np.maximum(arc, 0.0)
    d = np.where(blocked, wrap, straight)
    return float((d * RR).sum() / RR.sum())

@lru_cache(maxsize=None)
def mean_inzone_leg(rho, R):
    if R <= 1e-12:
        return 0.0
    RR, TH = _polar(0.0, R)
    x, y = RR * np.cos(TH), RR * np.sin(TH)
    dx, dy = x - rho, y
    L2 = dx**2 + dy**2
    # entry parameter: |d + t (x-d)| = R, smallest root
    b = 2 * rho * dx
    c = rho**2 - R**2
    disc = np.maximum(b**2 - 4 * L2 * c, 0.0)
    t = (-b - np.sqrt(disc)) / (2 * L2)
    leg = (1 - t) * np.sqrt(L2)
    return float((leg * RR).sum() / RR.sum())

def n_hubs_min(R, rho_b):
    """Equally spaced boundary hubs; farthest point is antipodal (N=1),
    at sqrt(2) R (N=2), and the centre, at R (N>=3)."""
    if R <= 1e-12:
        return 0
    if 2 * R <= rho_b + 1e-12:
        return 1
    if np.sqrt(2) * R <= rho_b + 1e-12:
        return 2
    if R <= rho_b + 1e-12:
        return 3
    return None                                     # infeasible

@lru_cache(maxsize=None)
def mean_bike_stem(R, N):
    if R <= 1e-12:
        return 0.0
    RR, TH = _polar(0.0, R)
    x, y = RR * np.cos(TH), RR * np.sin(TH)
    best = None
    for kk in range(N):
        a = 2 * np.pi * kk / N
        d = np.sqrt((x - R * np.cos(a)) ** 2 + (y - R * np.sin(a)) ** 2)
        best = d if best is None else np.minimum(best, d)
    return float((best * RR).sum() / RR.sum())

@lru_cache(maxsize=None)
def mean_feeder(rho, R, N):
    a = 2 * np.pi * np.arange(N) / N
    return float(np.mean(np.sqrt(rho**2 + R**2 - 2 * rho * R * np.cos(a))))

if __name__ == "__main__":
    for rho in (8.0, 10.0):
        print(f"rho={rho}")
        for R in (1.0, 2.0, 3.0, 5.0):
            print(f"  R={R}: disc {mean_disc(rho,R):.4f} (series {series_disc(rho,R):.4f})"
                  f"  ann {mean_annulus(rho,R,5.0):.4f}  ann-avoid {mean_annulus_avoid(rho,R,5.0):.4f}"
                  f"  inleg {mean_inzone_leg(rho,R):.4f}")
    for R in (1.0, 1.75, 2.0, 2.47, 3.0, 3.5):
        N = n_hubs_min(R, 3.5)
        print(f"R={R}: Nmin={N} dB={mean_bike_stem(R,N):.3f} (dB/R={mean_bike_stem(R,N)/R:.3f})"
              f" dT(8)={mean_feeder(8.0,R,N):.3f} | N=3: dB={mean_bike_stem(R,3):.3f} N=6: {mean_bike_stem(R,6):.3f}")
    print("check N=1 bike stem /R vs 32/(9pi)=", 32/(9*np.pi))


# ------------------------------------------------------------------
# Two-leg stems: length of each depot path inside the city disc
# ------------------------------------------------------------------
def _entry_dist(rho, x, y, Rb):
    """Distance from the depot (rho,0) to the point where the straight
    segment to (x,y) enters the city disc of radius Rb (targets inside
    the city)."""
    dx, dy = x - rho, y
    L2 = dx**2 + dy**2
    b = 2 * rho * dx
    c = rho**2 - Rb**2
    disc = np.maximum(b**2 - 4 * L2 * c, 0.0)
    t = (-b - np.sqrt(disc)) / (2 * L2)
    return t * np.sqrt(L2)

@lru_cache(maxsize=None)
def stem_legs(rho, R0, R1, Rb, avoid_R=0.0):
    """Mean (total length, length inside the city disc) of depot paths
    to uniform targets in the ring R0 <= r <= R1.  With avoid_R > 0 the
    path may not enter the open disc of radius avoid_R (diesel tours
    bound for the annulus): tangent-arc-tangent where the straight
    segment is blocked."""
    if R1 - R0 < 1e-9:
        R0 = max(0.0, R1 - 1e-6)
    RR, TH = _polar(R0, R1)
    x, y = RR * np.cos(TH), RR * np.sin(TH)
    straight = np.sqrt((x - rho) ** 2 + y**2)
    out_straight = _entry_dist(rho, x, y, Rb)
    if avoid_R > 1e-12:
        R = avoid_R
        dx, dy = x - rho, y
        t = np.clip(-(rho * dx) / (dx**2 + dy**2), 0.0, 1.0)
        cx, cy = rho + t * dx, t * dy
        blocked = (cx**2 + cy**2) < R**2 - 1e-12
        ang = np.abs(np.arctan2(y, x))
        arc = ang - np.arccos(R / rho) - np.arccos(np.clip(R / RR, -1, 1))
        wrap = np.sqrt(rho**2 - R**2) + np.sqrt(np.maximum(RR**2 - R**2, 0)) \
            + R * np.maximum(arc, 0.0)
        phi = np.arcsin(R / rho)                      # tangent direction
        out_wrap = rho * np.cos(phi) - np.sqrt(Rb**2 - (rho * np.sin(phi)) ** 2)
        total = np.where(blocked, wrap, straight)
        outside = np.where(blocked, out_wrap, out_straight)
    else:
        total, outside = straight, out_straight
    w = RR.sum()
    mt = float((total * RR).sum() / w)
    mo = float((outside * RR).sum() / w)
    return mt, mt - mo

@lru_cache(maxsize=None)
def feeder_legs(rho, R, N, Rb):
    a = 2 * np.pi * np.arange(N) / N
    x, y = R * np.cos(a), R * np.sin(a)
    tot = np.sqrt((x - rho) ** 2 + y**2)
    out = _entry_dist(rho, x, y, Rb)
    return float(tot.mean()), float((tot - out).mean())
