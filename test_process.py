"""
Title: Applying the Semi-Implicit Scheme to the 1D Linearised Shallow Water Equation
Author: Maiurie Rasakulasuriar 

Solver for the linearised shallow-water equations on a periodic staggered C-grid:
    u_t + g h_x = 0,    h_t + H u_x = 0

Time integration uses the alpha (theta) method:
    alpha = 0 : Forward Euler,  alpha = 0.5 : Crank-Nicolson,  alpha = 1 : Backward Euler
"""

from dataclasses import dataclass
import numpy as np
from scipy.sparse import diags
from scipy.sparse.linalg import splu

# Initial conditions (labels used for plot titles). "cosine_standing" is not used in the report.
INITIAL_CONDITIONS = {
    "sine_standing": "Sine standing wave",
    "cosine_standing": "Cosine standing wave",
    "travelling_wave": "Right-travelling wave",
    "two_mode": "Two-mode standing wave",
}

# Standing waves as terms (j, weight, phase shift): h = A sum w sin(jkx + s) cos(j w t)
STANDING_WAVES = {
    "sine_standing": [(1, 1.0, 0.0)],
    "cosine_standing": [(1, 1.0, np.pi / 2)],
    "two_mode": [(1, 1.0, 0.0), (2, 0.5, 0.0)],
}

@dataclass
class SimulationResult:
    """Output of one simulation."""
    x_h: np.ndarray
    x_u: np.ndarray
    times: np.ndarray
    h: np.ndarray
    u: np.ndarray
    dt: float
    dx: float
    nt: int
    courant: float
    requested_courant: float
    alpha: float
    stable: bool
    stability_message: str

def gravity_wave_speed(g, H):
    return np.sqrt(g * H)

def make_grid(L, Nx):
    """Periodic C-grid: height at x_h = j dx, velocity at x_u = (j + 1/2) dx."""
    dx = L / Nx
    return np.arange(Nx) * dx, (np.arange(Nx) + 0.5) * dx, dx

def analytical_solution(x_h, x_u, t, L, amplitude, H, cg, *, mode=1, condition="sine_standing"):
    """Exact (u, h) at time t, each on its own staggered grid points."""
    k = 2.0 * np.pi * mode / L
    a = cg * amplitude / H
    if condition == "travelling_wave":
        return a * np.sin(k * (x_u - cg * t)), amplitude * np.sin(k * (x_h - cg * t))
    if condition not in STANDING_WAVES:
        raise ValueError(f"Unknown initial condition '{condition}'. Choose from {list(INITIAL_CONDITIONS)}.")
    terms = STANDING_WAVES[condition]
    h = amplitude * sum(w * np.sin(j * k * x_h + s) * np.cos(j * k * cg * t) for j, w, s in terms)
    u = -a * sum(w * np.cos(j * k * x_u + s) * np.sin(j * k * cg * t) for j, w, s in terms)
    return u, h

def initial_conditions(x_h, x_u, L, amplitude, H, cg, *, mode=1, condition="sine_standing"):
    """Initial (u0, h0): the analytical solution at t = 0."""
    return analytical_solution(x_h, x_u, 0.0, L, amplitude, H, cg, mode=mode, condition=condition)

def normalised_l2_error(numerical, exact):
    """Relative L2 error: ||numerical - exact|| / ||exact||."""
    return np.linalg.norm(numerical - exact) / np.linalg.norm(exact)

def last_valid_index(result):
    """Index of the last time level containing finite data."""
    valid = np.isfinite(result.h).all(axis=1) & np.isfinite(result.u).all(axis=1)
    return int(np.where(valid)[0][-1]) if valid.any() else 0

def grad(f, dx):
    """Forward difference: h-points -> u-points."""
    return (np.roll(f, -1) - f) / dx

def div(f, dx):
    """Backward difference: u-points -> h-points."""
    return (f - np.roll(f, 1)) / dx

def _implicit_height_solver(Nx, q):
    """Factorise the cyclic tridiagonal matrix M once; return a solver for M h = rhs."""
    M = diags(
        [-q * np.ones(Nx - 1), (1 + 2 * q) * np.ones(Nx), -q * np.ones(Nx - 1)], [-1, 0, 1], format="lil"
    )
    M[0, -1] = M[-1, 0] = -q
    return splu(M.tocsc()).solve

def semi_implicit_solver(L, T, Nx, C, g, H, cg, alpha, u0, h0, *, max_amplitude_factor=1.0e4):
    """
    Integrate the linearised shallow-water equations to time T with Nx cells and
    requested Courant number C. The run stops early (stable=False) if the amplitude
    exceeds max_amplitude_factor times its initial value; unused time levels stay NaN.
    """
    x_h, x_u, dx = make_grid(L, Nx)
    nt = max(1, int(round(T / (C * dx / cg))))  # whole number of steps reaching T exactly
    dt = T / nt
    h = np.full((nt + 1, Nx), np.nan)
    u = np.full((nt + 1, Nx), np.nan)
    h[0], u[0] = h0, u0
    solve_height = _implicit_height_solver(Nx, alpha**2 * cg**2 * dt**2 / dx**2)
    amplitude_limit = max_amplitude_factor * max(np.max(np.abs(h0)), np.max(np.abs(u0)), 1e-30)
    stable, message = True, "Simulation completed."
    for n in range(nt):
        u_star = u[n] - (1 - alpha) * g * dt * grad(h[n], dx)
        h_star = h[n] - (1 - alpha) * H * dt * div(u[n], dx) - alpha * H * dt * div(u_star, dx)
        h[n + 1] = solve_height(h_star)
        u[n + 1] = u_star - alpha * g * dt * grad(h[n + 1], dx)
        if not max(np.max(np.abs(h[n + 1])), np.max(np.abs(u[n + 1]))) <= amplitude_limit:  # also catches NaN
            stable, message = False, f"Blow-up at time step {n + 1}; remaining time levels not computed."
            break
    return SimulationResult(
        x_h, x_u, np.linspace(0.0, T, nt + 1), h, u, dt, dx, nt, cg * dt / dx, C, alpha, stable, message
    )

def final_errors(result, L, amplitude, H, cg, *, mode=1, condition="sine_standing"):
    """Final-time normalised L2 errors (height, velocity); NaN if the run blew up."""
    if not result.stable:
        return np.nan, np.nan
    u_exact, h_exact = analytical_solution(result.x_h, result.x_u, result.times[-1], L, amplitude, H, cg, mode=mode, condition=condition)
    return normalised_l2_error(result.h[-1], h_exact), normalised_l2_error(result.u[-1], u_exact)
