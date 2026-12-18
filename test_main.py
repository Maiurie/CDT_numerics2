"""
Title: Applying the Semi-Implicit Scheme to the 1D Linearised Shallow Water Equation
Author: Maiurie Rasakulasuriar 

main_shallow.py

Runs all shallow-water experiments for three initial conditions.

Experiments:
    1. Error against alpha.
    2. Spatial convergence.
    3. Final height and velocity profiles.
    4. Height and velocity time evolution.
    5. Time-step convergence against Courant number.

Each initial condition has its own output directory.
"""

import os
import csv
import numpy as np

from test_process import (INITIAL_CONDITIONS, gravity_wave_speed, make_grid, initial_conditions,
                             semi_implicit_solver, final_errors)
from test_plot import (plot_error_vs_alpha, plot_convergence, observed_orders, plot_final_profiles,
                          plot_evolution, plot_timestep_convergence,
                          plot_timestep_convergence_cn_reference)

# --- PHYSICAL PARAMETERS ---
L = 8.0e6
H = 10.0e3
g = 10.0
T = 10_000.0
A = 100.0
MODE = 1
CG = gravity_wave_speed(g, H)  # gravity-wave speed

# --- EXPERIMENT PARAMETERS ---

# Alpha sensitivity experiment.
NX_STANDARD = 100
ALPHA_VALUES = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.55, 0.6, 0.7, 0.8, 0.9, 1.0]

# Experiments comparing the three main time schemes.
COMPARISON_ALPHAS = [0.0, 0.5, 1.0]

# Spatial convergence experiment.
CONVERGENCE_NX = [20, 30, 40, 60, 80, 120, 160, 240, 320, 480, 640]

# Time-step convergence experiment.
# Keep Nx fixed so that the spatial discretisation is unchanged.
TIMESTEP_NX = 100

TIMESTEP_COURANTS = [1.0, 0.8, 0.6, 0.4, 0.25, 0.15, 0.1]

# Courant number used for the other experiments.
STANDARD_COURANT = 1.0

# Output folder.
OUTPUT_ROOT = "shallow_water_output"

# --- SHARED PLOT COLOURS ---
ALPHA_COLOURS = {
    0.0: "#17365D",  # Dark blue: Forward Euler
    0.5: "#C00000",  # Red: Crank-Nicolson
    1.0: "#006400",  # Green: Backward Euler
    }

# --- GENERAL FUNCTIONS ---

def make_output_directory(condition):
    """Create an output directory for one initial condition."""
    folder = os.path.join(OUTPUT_ROOT, condition)
    os.makedirs(folder, exist_ok=True)
    return folder

def run_one(Nx, alpha, courant, condition):
    """
    Run one simulation and calculate its final-time errors.

    Returns:
        result, height_error, velocity_error
    """
    x_h, x_u, dx = make_grid(L, Nx)
    u0, h0 = initial_conditions(x_h, x_u, L, A, H, CG, mode=MODE, condition=condition)
    result = semi_implicit_solver(L=L, T=T, Nx=Nx, C=courant, g=g, H=H, cg=CG, alpha=alpha, u0=u0, h0=h0)
    error_h, error_u = final_errors(result, L, A, H, CG, mode=MODE, condition=condition)
    return result, error_h, error_u

def save_csv(filepath, headers, rows):
    """Write a list of rows to a CSV file."""
    with open(filepath, "w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(headers)
        writer.writerows(rows)
    print(f"Saved: {filepath}")

# --- EXPERIMENT 0: TIME EVOLUTION ---

def run_time_evolution_experiment(condition, output_dir):
    """
    Plot height and velocity at four times using alpha=0.5.
    """
    print("\nTime evolution experiment")
    print("-------------------------")
    result, error_h, error_u = run_one(
        Nx=NX_STANDARD, alpha=0.5, courant=STANDARD_COURANT, condition=condition
    )
    plot_evolution(result, output_dir, L, A, g, H, MODE, condition, INITIAL_CONDITIONS[condition])

'''
# --- EXPERIMENT 0: FINAL PROFILES---

def run_profile_experiments(condition, output_dir):
    """
    Run alpha=0, 0.5 and 1 simulations.

    Use the results for:
        - Final height and velocity profiles.
        - Discrete energy conservation.
    """
    print("\nFinal profiles experiment")
    print("------------------------------------")
    profile_results = {}
    rows = []
    for alpha in COMPARISON_ALPHAS:
        print(f"  Initial condition: {condition}, alpha={alpha}")
        result, error_h, error_u = run_one(
            Nx=NX_STANDARD, alpha=alpha, courant=STANDARD_COURANT, condition=condition
        )
        profile_results[alpha] = result
        rows.append(
            [alpha, result.dt, result.courant, error_h, error_u, result.stable, result.stability_message]
        )
    plot_final_profiles(
        profile_results,
        output_dir,
        L,
        A,
        H,
        CG,
        T,
        MODE,
        condition,
        INITIAL_CONDITIONS[condition],
        alpha_colours=ALPHA_COLOURS,
    )
'''

# --- EXPERIMENT 1: TIME-STEP CONVERGENCE ---

def run_timestep_convergence(condition, output_dir):
    """
    Examine time-step convergence for alpha=0, 0.5 and 1.

    Nx is held fixed while the Courant number is varied.
    All three alpha values are plotted on the same axes.
    """
    print("\nTime-step convergence experiment")
    print("--------------------------------")
    actual_courants = {alpha: [] for alpha in COMPARISON_ALPHAS}
    height_errors = {alpha: [] for alpha in COMPARISON_ALPHAS}
    velocity_errors = {alpha: [] for alpha in COMPARISON_ALPHAS}
    rows = []
    for courant in TIMESTEP_COURANTS:
        for alpha in COMPARISON_ALPHAS:
            print(f"  Initial condition: {condition}, Courant={courant}, alpha={alpha}")
            result, error_h, error_u = run_one(
                Nx=TIMESTEP_NX, alpha=alpha, courant=courant, condition=condition
            )
            actual_courants[alpha].append(result.courant)
            height_errors[alpha].append(error_h)
            velocity_errors[alpha].append(error_u)
            rows.append(
                [
                    courant,
                    result.courant,
                    alpha,
                    result.dt,
                    error_h,
                    error_u,
                    result.stable,
                    result.stability_message,
                ]
            )
    plot_timestep_convergence(actual_courants,height_errors,velocity_errors,output_dir,
        INITIAL_CONDITIONS[condition],alpha_colours=ALPHA_COLOURS)
    plot_timestep_convergence_cn_reference(actual_courants, height_errors, velocity_errors, output_dir, INITIAL_CONDITIONS[condition])
    save_csv(os.path.join(output_dir, "timestep_convergence.csv"),
        ["requested_courant","actual_courant","alpha","dt","height_l2_error","velocity_l2_error",
            "completed","message",],rows)

# --- EXPERIMENT 2: SPATIAL CONVERGENCE ---
def run_spatial_convergence(condition, output_dir):
    """
    Run spatial convergence experiments for alpha=0, 0.5 and 1.

    The Courant number is held approximately fixed while Nx varies.
    """
    print("\nSpatial convergence experiment")
    print("------------------------------")
    dx_values = []
    errors_by_alpha = {alpha: {"height": [], "velocity": []} for alpha in COMPARISON_ALPHAS}
    rows = []
    for Nx in CONVERGENCE_NX:
        dx = L / Nx
        dx_values.append(dx)
        for alpha in COMPARISON_ALPHAS:
            print(f"  Initial condition: {condition}, Nx={Nx}, alpha={alpha}")
            result, error_h, error_u = run_one(
                Nx=Nx, alpha=alpha, courant=STANDARD_COURANT, condition=condition
            )
            errors_by_alpha[alpha]["height"].append(error_h)
            errors_by_alpha[alpha]["velocity"].append(error_u)
            rows.append([Nx, dx, alpha, result.courant, error_h, error_u, result.stable])
    plot_results = {a: (errors_by_alpha[a]["height"], errors_by_alpha[a]["velocity"]) for a in COMPARISON_ALPHAS}
    plot_convergence(
        dx_values, plot_results, output_dir, INITIAL_CONDITIONS[condition], alpha_colours=ALPHA_COLOURS
    )
    save_csv(
        os.path.join(output_dir, "spatial_convergence.csv"),
        ["Nx", "dx", "alpha", "actual_courant", "height_l2_error", "velocity_l2_error", "completed"],
        rows,
    )
    # Print observed orders.
    print("\nObserved spatial convergence orders")
    print("-----------------------------------")
    for alpha in COMPARISON_ALPHAS:
        height_orders = observed_orders(dx_values, errors_by_alpha[alpha]["height"])
        velocity_orders = observed_orders(dx_values, errors_by_alpha[alpha]["velocity"])
        print(f"\nalpha = {alpha}")
        print("Height orders:")
        print(height_orders)
        print("Velocity orders:")
        print(velocity_orders)

# --- EXPERIMENT 3: ERROR AGAINST ALPHA ---
def run_alpha_experiment(condition, output_dir):
    """
    Calculate final height and velocity errors for a range of alpha.
    """
    print("\nAlpha sensitivity experiment")
    print("----------------------------")
    height_errors = []
    velocity_errors = []
    rows = []
    for alpha in ALPHA_VALUES:
        print(f"  Initial condition: {condition}, alpha={alpha}")
        result, error_h, error_u = run_one(
            Nx=NX_STANDARD, alpha=alpha, courant=STANDARD_COURANT, condition=condition
        )
        height_errors.append(error_h)
        velocity_errors.append(error_u)
        rows.append([alpha, result.courant, error_h, error_u, result.stable, result.stability_message])
    save_csv(os.path.join(output_dir, "alpha_errors.csv"),
        ["alpha", "actual_courant", "height_l2_error", "velocity_l2_error", "completed", "message"],
        rows,)
    plot_error_vs_alpha(ALPHA_VALUES, height_errors, velocity_errors, output_dir, INITIAL_CONDITIONS[condition])


# --- RUN ALL EXPERIMENTS FOR ONE INITIAL CONDITION ---

def run_condition(condition):
    """Run every experiment for one initial condition."""
    label = INITIAL_CONDITIONS[condition]
    output_dir = make_output_directory(condition)
    print("\n")
    print("=" * 65)
    print(f"RUNNING EXPERIMENTS: {label}")
    print("=" * 65)
    run_alpha_experiment(condition, output_dir)
    run_spatial_convergence(condition, output_dir)
    #run_profile_experiments(condition, output_dir)
    run_time_evolution_experiment(condition, output_dir)
    run_timestep_convergence(condition, output_dir)
    print("\nFinished:", label)
    print("Output directory:", output_dir)

# --- MAIN PROGRAM ---

def main():
    print("=" * 65)
    print("LINEARISED SHALLOW-WATER MODEL")
    print("=" * 65)
    print(f"Domain length L       = {L:.3e} m")
    print(f"Mean depth H          = {H:.3e} m")
    print(f"Gravity g             = {g:.3f} m/s^2")
    print(f"Wave speed            = {CG:.3f} m/s")
    print(f"Final time T          = {T:.3f} s")
    print(f"Amplitude A           = {A:.3f} m")
    print(f"Fourier mode          = {MODE}")
    print(f"Standard Nx           = {NX_STANDARD}")
    print(f"Standard Courant      = {STANDARD_COURANT}")
    print("\nInitial conditions:")
    for key, label in INITIAL_CONDITIONS.items():
        print(f"  {key}: {label}")
    os.makedirs(OUTPUT_ROOT, exist_ok=True)
    for condition in INITIAL_CONDITIONS:
        run_condition(condition)
    print("\n")
    print("=" * 65)
    print("ALL EXPERIMENTS COMPLETED")
    print("=" * 65)
    print("Results saved in:", OUTPUT_ROOT)

if __name__ == "__main__":
    main()
