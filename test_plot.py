"""
Title: Applying the Semi-Implicit Scheme to the 1D Linearised Shallow Water Equation
Author: Maiurie Rasakulasuriar 

plot_shallow.py

Plotting functions for the linearised shallow-water model.
All plots include the name of the initial condition in the title.
"""

import os
import numpy as np
import matplotlib.pyplot as plt

from matplotlib.colors import LinearSegmentedColormap
from test_process import analytical_solution, last_valid_index

# ------------------------------------------------------------
# General plotting utilities
# ------------------------------------------------------------

def save_figure(fig, output_dir, filename):
    """Save a figure and close it."""
    os.makedirs(output_dir, exist_ok=True)
    filepath = os.path.join(output_dir, filename)
    fig.savefig(filepath, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {filepath}")

def _safe_log_plot(ax, x, y, label, **kwargs):
    """Plot only finite, positive values on logarithmic axes."""
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    valid = np.isfinite(x) & np.isfinite(y) & (x > 0.0) & (y > 0.0)
    if np.any(valid):
        kwargs.setdefault("marker", "o")
        kwargs.setdefault("markersize", 3)
        kwargs.setdefault("linewidth", 1.6)
        ax.loglog(x[valid], y[valid], label=label, **kwargs)

# ------------------------------------------------------------
# L2 error against alpha
# ------------------------------------------------------------

def plot_error_vs_alpha(alpha_values, height_errors, velocity_errors, output_dir, condition_label):
    """Plot height and velocity L2 errors against alpha."""
    fig, ax = plt.subplots(figsize=(8, 5.5))
    # Height: dark blue, solid line.
    ax.plot(alpha_values,height_errors,color="#17365D",marker="o",markersize=4,
        linewidth=1.8,linestyle="-",label="Height L2 error")
    
    # Velocity: red, solid line.
    ax.plot(alpha_values,velocity_errors,color="#C00000",marker="o",markersize=4,
        linewidth=1.8,linestyle="-",label="Velocity L2 error")
    ax.set_xlabel(r"Time-stepping parameter, $\alpha$", fontsize=12)
    ax.set_ylabel("Normalised L2 error", fontsize=12)
    ax.set_title(f"L2 error against alpha: {condition_label}", fontsize=13)
    ax.set_xlim(min(alpha_values) - 0.02, max(alpha_values) + 0.02)
    ax.grid(True, which="major", alpha=0.25, linewidth=0.7)
    ax.grid(False, which="minor")
    ax.legend(frameon=False, fontsize=10)
    fig.tight_layout()
    save_figure(fig, output_dir, "error_against_alpha.png")

# ------------------------------------------------------------
# Observed convergence orders
# ------------------------------------------------------------

def observed_orders(dx_values, errors):
    """
    Estimate observed convergence orders between adjacent grid sizes.

    Error is assumed to behave approximately as:

        error proportional to dx**p
    """
    dx_values = np.asarray(dx_values, dtype=float)
    errors = np.asarray(errors, dtype=float)
    orders = np.full(len(dx_values) - 1, np.nan)
    for i in range(len(orders)):
        if (
            np.isfinite(errors[i])
            and np.isfinite(errors[i + 1])
            and errors[i] > 0.0
            and errors[i + 1] > 0.0
            and dx_values[i] > 0.0
            and dx_values[i + 1] > 0.0
        ):
            orders[i] = np.log(errors[i + 1] / errors[i]) / np.log(dx_values[i + 1] / dx_values[i])
    return orders

# ------------------------------------------------------------
# Spatial convergence
# ------------------------------------------------------------

def plot_convergence(dx_values, results, output_dir, condition_label, alpha_colours=None):
    """
    Plot spatial convergence for height and velocity.

    Produces full-range and zoomed-in plots.

    results:
        results[alpha] = (height_errors, velocity_errors)
    """
    dx_values = np.asarray(dx_values, dtype=float)
    if alpha_colours is None:
        alpha_colours = {0.0: "#17365D", 0.5: "#C00000", 1.0: "#006400"}
    def make_convergence_plot(zoom=False):
        fig, axes = plt.subplots(1, 2, figsize=(13, 5.5))
        for alpha, (height_errors, velocity_errors) in results.items():
            colour = alpha_colours.get(alpha, "#555555")
            height_errors = np.asarray(height_errors, dtype=float)
            velocity_errors = np.asarray(velocity_errors, dtype=float)
            _safe_log_plot(axes[0],dx_values,height_errors,label=rf"$\alpha={alpha}$",
                color=colour,markersize=3,linewidth=1.6)
            _safe_log_plot(axes[1],dx_values,velocity_errors,label=rf"$\alpha={alpha}$",
                color=colour,markersize=3,linewidth=1.6)
            
        # Add first- and second-order reference slopes.
        reference = results.get(0.5)
        if reference is not None:
            ref_h = np.asarray(reference[0], dtype=float)
            ref_u = np.asarray(reference[1], dtype=float)
            for ax, errors in zip(axes, [ref_h, ref_u]):
                valid = np.isfinite(dx_values) & np.isfinite(errors) & (dx_values > 0.0) & (errors > 0.0)
                if np.any(valid):
                    first = np.where(valid)[0][0]
                    anchor_dx = dx_values[first]
                    anchor_error = errors[first]
                    if zoom:
                        reference_dx = np.array([8.0e4, 2.0e5])
                    else:
                        reference_dx = np.array([np.min(dx_values), np.max(dx_values)])
                    first_order = anchor_error * reference_dx / anchor_dx
                    second_order = anchor_error * (reference_dx / anchor_dx) ** 2
                    ax.loglog(reference_dx,first_order,color="#555555",
                        linestyle="--",linewidth=1.1,label="First-order reference")
                    ax.loglog(reference_dx,second_order,color="#777777",
                        linestyle=":",linewidth=1.1,label="Second-order reference")
        axes[0].set_xlabel(r"Grid spacing, $\Delta x$ (m)")
        axes[0].set_ylabel("Normalised L2 height error")
        axes[0].set_title("Height convergence")
        axes[1].set_xlabel(r"Grid spacing, $\Delta x$ (m)")
        axes[1].set_ylabel("Normalised L2 velocity error")
        axes[1].set_title("Velocity convergence")
        for ax in axes:
            ax.grid(True, which="major", alpha=0.15, linewidth=0.6)
            ax.grid(False, which="minor")
            ax.tick_params(axis="both", which="major", labelsize=9)
            ax.legend(frameon=False, fontsize=9)
            if zoom:
                ax.set_xlim(8.0e4, 2.0e5)
        if zoom:
            title = f"Spatial convergence (zoomed): {condition_label}"
            filename = "spatial_convergence_zoom.png"
        else:
            title = f"Spatial convergence: {condition_label}"
            filename = "spatial_convergence.png"
        fig.suptitle(title, fontsize=13)
        fig.tight_layout()
        save_figure(fig, output_dir, filename)
    make_convergence_plot(zoom=False)
    make_convergence_plot(zoom=True)

# ------------------------------------------------------------
# Final profiles
# ------------------------------------------------------------

def plot_final_profiles(results, output_dir, L, amplitude, H, cg, T, mode, condition, condition_label, alpha_colours=None):
    """Plot final height and velocity profiles."""
    if alpha_colours is None:
        alpha_colours = {0.0: "#17365D", 0.5: "#C00000", 1.0: "#006400"}
    fig, axes = plt.subplots(2, 1, figsize=(11, 9))
    dense_x = np.linspace(0.0, L, 1000, endpoint=False)
    u_exact, h_exact = analytical_solution(dense_x, dense_x, T, L, amplitude, H, cg, mode=mode, condition=condition)
    for alpha, result in results.items():
        index = last_valid_index(result)
        if index != result.nt:
            print(f"Warning: alpha={alpha} did not reach final time " "for the final-profile plot.")
            continue
        colour = alpha_colours.get(alpha, "#555555")
        axes[0].plot(result.x_h,result.h[index],color=colour,marker="o",markersize=2,
            linestyle="-",linewidth=1.5,label=rf"Numerical, $\alpha={alpha}$")
        axes[1].plot(result.x_u,result.u[index],color=colour,marker="o",markersize=2,
            linestyle="-",linewidth=1.5,label=rf"Numerical, $\alpha={alpha}$",)
    axes[0].plot(dense_x, h_exact, color="black", linestyle="--", linewidth=2, label="Analytical")
    axes[1].plot(dense_x, u_exact, color="black", linestyle="--", linewidth=2, label="Analytical")
    axes[0].set_ylabel("Height perturbation, h (m)")
    axes[0].set_title("Final height profile")
    axes[0].grid(True, alpha=0.25)
    axes[0].legend(frameon=False)
    axes[1].set_xlabel("x (m)")
    axes[1].set_ylabel("Velocity, u (m/s)")
    axes[1].set_title("Final velocity profile")
    axes[1].grid(True, alpha=0.25)
    axes[1].legend(frameon=False)
    fig.suptitle(f"Final profiles at t={T:g} s: {condition_label}")
    fig.tight_layout()
    save_figure(fig, output_dir, "final_profiles.png")

# ------------------------------------------------------------
# Time evolution
# ------------------------------------------------------------

def plot_evolution(result, output_dir, L, amplitude, g, H, mode, condition, condition_label):
    """
    Plot height and velocity at four times:
        0, T/3, 2T/3, T

    Uses the Crank-Nicolson result.
    """
    T = result.times[-1]
    requested_times = [0.0, T / 3.0, 2.0 * T / 3.0, T]
    # Blue-to-green colour gradient.
    blue_green = LinearSegmentedColormap.from_list("blue_green", ["#174EA6", "#168AAD", "#159D8C", "#176B3A"])
    colours = blue_green(np.linspace(0.0, 1.0, len(requested_times)))
    fig, axes = plt.subplots(2, 1, figsize=(11, 9))
    for target_time, colour in zip(requested_times, colours):
        index = int(np.argmin(np.abs(result.times - target_time)))
        if not np.all(np.isfinite(result.h[index])):
            continue
        actual_time = result.times[index]
        axes[0].plot(result.x_h, result.h[index], color=colour, linewidth=1.8, label=f"t = {actual_time:.0f} s")
        axes[1].plot(result.x_u, result.u[index], color=colour, linewidth=1.8, label=f"t = {actual_time:.0f} s")
    axes[0].set_ylabel("Height perturbation, h (m)")
    axes[0].set_title("Height evolution")
    axes[1].set_xlabel("x (m)")
    axes[1].set_ylabel("Velocity, u (m/s)")
    axes[1].set_title("Velocity evolution")
    for ax in axes:
        ax.grid(True, which="major", alpha=0.25, linewidth=0.7)
        ax.grid(False, which="minor")
        ax.legend(frameon=False, fontsize=10)
    fig.suptitle(f"Time evolution: {condition_label}", fontsize=13)
    fig.tight_layout()
    save_figure(fig, output_dir, "time_evolution.png")

# ------------------------------------------------------------
# Time-step convergence
# ------------------------------------------------------------

def plot_timestep_convergence(courant_values, height_errors, velocity_errors, output_dir, condition_label, alpha_colours=None):
    """
    Plot final L2 error against actual Courant number.

    Inputs are dictionaries keyed by alpha:

        courant_values[alpha] = actual Courant numbers
        height_errors[alpha] = height errors
        velocity_errors[alpha] = velocity errors
    """
    if alpha_colours is None:
        alpha_colours = {0.0: "#17365D", 0.5: "#C00000", 1.0: "#006400"}
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    for alpha in [0.0, 0.5, 1.0]:
        if alpha not in courant_values or alpha not in height_errors or alpha not in velocity_errors:
            continue
        colour = alpha_colours.get(alpha, "#555555")
        _safe_log_plot(axes[0],courant_values[alpha],height_errors[alpha],label=rf"$\alpha={alpha}$",
            color=colour,marker="o",markersize=4,linewidth=1.7,)
        _safe_log_plot(axes[1],courant_values[alpha],velocity_errors[alpha],label=rf"$\alpha={alpha}$",
            color=colour,marker="o",markersize=4,linewidth=1.7,)
    axes[0].set_xlabel("Courant number, C")
    axes[0].set_ylabel("Normalised L2 height error")
    axes[0].set_title("Height time-step convergence")
    axes[1].set_xlabel("Courant number, C")
    axes[1].set_ylabel("Normalised L2 velocity error")
    axes[1].set_title("Velocity time-step convergence")
    for ax in axes:
        ax.grid(True, which="both", alpha=0.25, linewidth=0.6)
        ax.legend(frameon=False)
    fig.suptitle(f"Time-step convergence: {condition_label}")
    fig.tight_layout()
    save_figure(fig, output_dir, "timestep_convergence.png")

def plot_timestep_convergence_cn_reference(courant_values, height_errors, velocity_errors, output_dir, condition_label):
    """
    Additional log-log Courant convergence plot for Crank-Nicolson only.

    Adds faint reference slopes:
      - Gradient 1, anchored at the smallest Courant number.
      - Gradient 2, anchored at the largest Courant number.
    """
    alpha = 0.5
    C = np.asarray(courant_values[alpha], dtype=float)
    err_h = np.asarray(height_errors[alpha], dtype=float)
    err_u = np.asarray(velocity_errors[alpha], dtype=float)
    # Sort by Courant number.
    order = np.argsort(C)
    C = C[order]
    err_h = err_h[order]
    err_u = err_u[order]
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    datasets = [(axes[0], err_h, "Height L2 error"), (axes[1], err_u, "Velocity L2 error")]
    for ax, errors, ylabel in datasets:
        # Keep only finite, positive values for log-log plotting.
        valid = np.isfinite(C) & np.isfinite(errors) & (C > 0) & (errors > 0)
        x = C[valid]
        y = errors[valid]
        if len(x) == 0:
            ax.set_title(ylabel)
            ax.text(0.5, 0.5, "No valid data", transform=ax.transAxes, ha="center", va="center")
            continue
        ax.loglog(
            x, y, "o-", color="#C00000", linewidth=1.8, markersize=5, label=r"Crank--Nicolson ($\alpha=0.5$)"
        )
        # Reference line of gradient 1, anchored at the
        # smallest available Courant number.
        x1 = x[0]
        y1 = y[0]
        reference_x = np.linspace(x1, x[-1], 100)
        reference_y1 = y1 * (reference_x / x1) ** 1
        ax.loglog(reference_x,reference_y1,"--",color="#555555",alpha=0.45,
            linewidth=1.3,label="Reference slope 1")
        # Reference line of gradient 2, anchored at the
        # largest available Courant number.
        x2 = x[-1]
        y2 = y[-1]
        reference_y2 = y2 * (reference_x / x2) ** 2
        ax.loglog(reference_x,reference_y2,":",color="#555555",alpha=0.45,
            linewidth=1.5,label="Reference slope 2")
        ax.set_xlabel("Courant number, C")
        ax.set_ylabel(ylabel)
        ax.set_title(ylabel)
        ax.grid(True, which="both", alpha=0.25, linewidth=0.6)
        ax.legend()
    fig.suptitle(f"Crank-Nicolson time-step convergence: {condition_label}")
    fig.tight_layout()
    save_figure(fig, output_dir, "timestep_convergence_cn_reference.png")
