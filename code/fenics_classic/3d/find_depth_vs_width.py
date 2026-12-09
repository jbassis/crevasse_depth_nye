"""
Estimate first steady crevasse depth versus shelf width.

Requires centerline-symmetric versions of:
    make_mesh_3d.py
    solve_elastic_3d.py

The mesher must support crevasse_depth = 0.

The solver should use local DG projection and return:
    effective_stress_xx
    stress_xx
    stress_zz

Reference stability is computed from an uncrevassed solution
for each shelf width.

Metric options:
    "local":
        Opening stress above the upstream-most crevasse at y=0.
        Reference S uses that location's vertical column average.

    "centerline_average":
        Mean opening stress above all crevasses at y=0.
        Reference S uses the mean of their vertical column metrics.

    "front_average":
        Mean opening stress across all upper crevasse fronts.
        Reference S uses the domain-volume-average stress metric.

Reference stress metric:
    sigma_xx - sigma_zz = 2*txx + tyy

Sampling occurs a fixed distance above each tip.

Only the first positive-to-negative crossing is interpolated.
No extrapolation is used if a crossing is not bracketed.

Intended for serial execution.
"""

import csv
import gc

import numpy as np
import matplotlib.pyplot as plt
plt.ion()
plt.close()
from dolfin import Measure, Constant, assemble

from make_mesh_3d import create_ice_shelf_mesh
from solve_elastic_3d import solve_elastic_ice_shelf


# ------------------------------------------------------------
# Select ONE metric
# ------------------------------------------------------------

stress_metric = "front_average"

# Options:
# stress_metric = "centerline_average"
# stress_metric = "front_average"
# stress_metric = "local"


# ------------------------------------------------------------
# Geometry and sweep
# ------------------------------------------------------------

ice_thickness = 400.0

domain_length_in_thicknesses = 8.0
crevasse_spacing_in_thicknesses = 0.25
crevasse_opening = 1.0

# Fraction of FULL shelf width occupied by centered crevasses.
crevasse_width_fraction = 0.4

depth_fractions = np.array([
    0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8
])

shelf_widths_in_thicknesses = np.array([4.0,8.0, 16.0, 32.0])

length = domain_length_in_thicknesses * ice_thickness

crevasse_spacing = (
    crevasse_spacing_in_thicknesses * ice_thickness
)

first_crevasse_offset = crevasse_spacing / 2.0


# ------------------------------------------------------------
# Mesh and sampling
# ------------------------------------------------------------

mesh_size = ice_thickness / 4.0
crevasse_mesh_size = ice_thickness / 8.0

boundary_tolerance = 1.0e-7

vertical_sampling_distance = crevasse_mesh_size / 4.0

number_of_reference_vertical_samples = 101
reference_surface_offset = 1.0e-6 * ice_thickness

number_of_cross_flow_samples = 31

mesh_output_prefix = "steady_depth_width_mesh"


# ------------------------------------------------------------
# Material and flotation
# ------------------------------------------------------------

ice_density = 910.0
seawater_density = 1020.0
gravity = 9.81

youngs_modulus = 1.0e9
poissons_ratio = 0.33

shear_modulus = youngs_modulus / (
    2.0 * (1.0 + poissons_ratio)
)

sea_level = 0.0

bottom_elevation = (
    sea_level
    - ice_density / seawater_density * ice_thickness
)

surface_elevation = bottom_elevation + ice_thickness

loading_scale = (
    ice_density
    * gravity
    * ice_thickness
    * (1.0 - ice_density / seawater_density)
)


# ------------------------------------------------------------
# Boundary conditions
# ------------------------------------------------------------

front_boundary_condition = "water_pressure"
lateral_boundary_condition = "fixed"

# Used only for front displacement loading.
stability_parameter = 2.0

nominal_strain = loading_scale / (
    4.0 * shear_modulus * stability_parameter
)

front_displacement = nominal_strain * length

# Centerline amplitude of the parabolic upstream displacement.
back_displacement = 0.0


# ------------------------------------------------------------
# Output
# ------------------------------------------------------------

output_prefix = "steady_depth_" + stress_metric

samples_filename = output_prefix + "_samples.csv"
summary_filename = output_prefix + "_summary.csv"
array_filename = output_prefix + ".npz"
figure_filename = output_prefix + ".png"


# ------------------------------------------------------------
# Validation
# ------------------------------------------------------------

allowed_metrics = (
    "local",
    "centerline_average",
    "front_average",
)

if stress_metric not in allowed_metrics:
    raise ValueError(
        "stress_metric must be one of " + str(allowed_metrics)
    )

depth_fractions = np.asarray(depth_fractions, dtype=float)
shelf_widths_in_thicknesses = np.asarray(
    shelf_widths_in_thicknesses, dtype=float
)

if depth_fractions.size < 2:
    raise ValueError("At least two depths are required.")

if depth_fractions[0] != 0.0:
    raise ValueError("The first depth fraction must be zero.")

if np.any(np.diff(depth_fractions) <= 0.0):
    raise ValueError("Depth fractions must be strictly increasing.")

if np.any((depth_fractions < 0.0) | (depth_fractions >= 1.0)):
    raise ValueError("Depth fractions must lie in [0, 1).")

if (
    np.any(shelf_widths_in_thicknesses <= 0.0)
    or np.any(np.diff(shelf_widths_in_thicknesses) <= 0.0)
):
    raise ValueError("Shelf widths must be positive and increasing.")

if not 0.0 < crevasse_width_fraction <= 1.0:
    raise ValueError("crevasse_width_fraction must lie in (0, 1].")

if vertical_sampling_distance <= 0.0:
    raise ValueError("Sampling distance must be positive.")

if (
    depth_fractions.max() * ice_thickness
    + vertical_sampling_distance
    >= ice_thickness
):
    raise ValueError("A sampling point reaches the upper surface.")

if min(
    number_of_reference_vertical_samples,
    number_of_cross_flow_samples,
) < 2:
    raise ValueError("Use at least two samples per direction.")

crevasse_centers = np.arange(
    first_crevasse_offset,
    length,
    crevasse_spacing,
)

crevasse_centers = crevasse_centers[
    (crevasse_centers > crevasse_opening / 2.0)
    & (crevasse_centers < length - crevasse_opening / 2.0)
]

if crevasse_centers.size == 0:
    raise ValueError("No complete crevasses fit inside the domain.")

reference_elevations = np.linspace(
    bottom_elevation + reference_surface_offset,
    surface_elevation - reference_surface_offset,
    number_of_reference_vertical_samples,
)

print("Selected metric:", stress_metric)
print("Number of crevasses:", len(crevasse_centers))


# ------------------------------------------------------------
# Helpers
# ------------------------------------------------------------

def create_mesh(depth, shelf_width, prefix):
    return create_ice_shelf_mesh(
        length=length,
        width=float(shelf_width),
        ice_thickness=ice_thickness,
        crevasse_spacing=crevasse_spacing,
        crevasse_depth=float(depth),
        mesh_size=mesh_size,
        crevasse_width_fraction=crevasse_width_fraction,
        crevasse_opening=crevasse_opening,
        crevasse_mesh_size=crevasse_mesh_size,
        bottom_elevation=bottom_elevation,
        first_crevasse_offset=first_crevasse_offset,
        output_prefix=prefix,
    )


def solve_mesh(mesh, shelf_width):
    return solve_elastic_ice_shelf(
        mesh=mesh,
        length=length,
        width=float(shelf_width),
        surface_elevation=surface_elevation,
        shear_modulus=shear_modulus,
        front_boundary_condition=front_boundary_condition,
        front_displacement=front_displacement,
        lateral_boundary_condition=lateral_boundary_condition,
        sea_level=sea_level,
        boundary_tolerance=boundary_tolerance,
        ice_density=ice_density,
        seawater_density=seawater_density,
        gravity=gravity,
        back_displacement=back_displacement,
    )


def opening_stress_metric(results, elevation, shelf_width):
    field = results["effective_stress_xx"]

    if stress_metric == "local":
        value = float(
            field(
                float(crevasse_centers[0]),
                0.0,
                float(elevation),
            )
        )

    elif stress_metric == "centerline_average":
        samples = np.array([
            float(field(float(x), 0.0, float(elevation)))
            for x in crevasse_centers
        ])
        value = float(np.mean(samples))

    else:
        half_front_span = (
            crevasse_width_fraction * shelf_width / 2.0
        )

        # Equal-width midpoint quadrature along the half-front.
        y_positions = (
            (np.arange(number_of_cross_flow_samples) + 0.5)
            / number_of_cross_flow_samples
            * half_front_span
        )

        samples = np.array([
            [
                float(field(float(x), float(y), float(elevation)))
                for y in y_positions
            ]
            for x in crevasse_centers
        ])

        value = float(np.mean(samples))

    if not np.isfinite(value):
        raise RuntimeError("Non-finite opening-stress metric.")

    return value


def reference_stress_metric(results, mesh):
    xx = results["stress_xx"]
    zz = results["stress_zz"]

    if stress_metric == "local":
        selected_centers = crevasse_centers[:1]
        y_positions = np.array([0.0])

    elif stress_metric == "centerline_average":
        selected_centers = crevasse_centers
        y_positions = np.array([0.0])

    elif stress_metric == "front_average":
        selected_centers = crevasse_centers

        # Use the shelf width associated with this reference mesh.
        # The symmetric domain extends from y=0 to y=width/2.
        half_shelf_width = float(
            np.max(mesh.coordinates()[:, 1])
        )

        half_front_span = (
            crevasse_width_fraction * half_shelf_width
        )

        # Same cross-flow midpoint sampling as opening_stress_metric().
        y_positions = (
            (np.arange(number_of_cross_flow_samples) + 0.5)
            / number_of_cross_flow_samples
            * half_front_span
        )

    else:
        raise ValueError("Unknown stress metric: " + stress_metric)

    column_metrics = []

    for x in selected_centers:
        for y in y_positions:

            profile = np.array([
                float(
                    xx(float(x), float(y), float(z))
                    - zz(float(x), float(y), float(z))
                )
                for z in reference_elevations
            ])

            if not np.all(np.isfinite(profile)):
                raise RuntimeError(
                    "Non-finite reference stress profile."
                )

            # Vertical trapezoidal average for equally spaced samples.
            column_metric = float(
                np.mean(
                    0.5 * (profile[:-1] + profile[1:])
                )
            )

            column_metrics.append(column_metric)

    return float(np.mean(column_metrics))


def analytic_depths(reference_S):
    if not np.isfinite(reference_S) or reference_S <= 0.0:
        return np.nan, np.nan

    nye = ice_density / (seawater_density * reference_S)

    argument = (
        1.0
        - 2.0 * ice_density
        / (seawater_density * reference_S)
    )

    buck = (
        1.0 - np.sqrt(argument)
        if argument >= 0.0 else np.nan
    )

    return nye, buck


# ------------------------------------------------------------
# Allocate output arrays
# ------------------------------------------------------------

number_of_widths = len(shelf_widths_in_thicknesses)

sampled_stress = np.full(
    (len(depth_fractions), number_of_widths), np.nan
)

tetrahedron_counts = np.full_like(sampled_stress, np.nan)

reference_metrics = np.full(number_of_widths, np.nan)
reference_stability_numbers = np.full(number_of_widths, np.nan)

steady_depth_fractions = np.full(number_of_widths, np.nan)
bracket_lower = np.full(number_of_widths, np.nan)
bracket_upper = np.full(number_of_widths, np.nan)

nye_depths = np.full(number_of_widths, np.nan)
buck_depths = np.full(number_of_widths, np.nan)

statuses = np.full(number_of_widths, "not_run", dtype="U100")


def save_arrays():
    np.savez(
        array_filename,
        stress_metric=stress_metric,
        depth_fractions=depth_fractions,
        shelf_widths_in_thicknesses=shelf_widths_in_thicknesses,
        sampled_stress_Pa=sampled_stress,
        tetrahedron_counts=tetrahedron_counts,
        reference_stress_metrics_Pa=reference_metrics,
        reference_stability_numbers=reference_stability_numbers,
        steady_depth_fractions=steady_depth_fractions,
        steady_depths_m=steady_depth_fractions * ice_thickness,
        bracket_lower=bracket_lower,
        bracket_upper=bracket_upper,
        nye_depths=nye_depths,
        buck_depths=buck_depths,
        statuses=statuses,
        crevasse_width_fraction=crevasse_width_fraction,
        vertical_sampling_distance_m=vertical_sampling_distance,
    )


with open(samples_filename, "w", newline="") as output_file:
    csv.writer(output_file).writerow([
        "shelf_width_over_H",
        "depth_fraction",
        "effective_opening_stress_Pa",
        "reference_stress_metric_Pa",
        "reference_stability_number",
        "number_of_tetrahedra",
    ])

with open(summary_filename, "w", newline="") as output_file:
    csv.writer(output_file).writerow([
        "shelf_width_over_H",
        "reference_stress_metric_Pa",
        "reference_stability_number",
        "steady_depth_fraction",
        "steady_depth_m",
        "bracket_lower",
        "bracket_upper",
        "Nye_depth_fraction",
        "Buck_depth_fraction",
        "status",
    ])

save_arrays()


# ------------------------------------------------------------
# Sweep shelf widths
# ------------------------------------------------------------

for width_index, width_ratio in enumerate(
    shelf_widths_in_thicknesses
):
    shelf_width = float(width_ratio * ice_thickness)

    print(
        "\nReference simulation: shelf width/H =",
        width_ratio,
        flush=True,
    )

    mesh = create_mesh(
        0.0,
        shelf_width,
        "steady_depth_uncrevassed_reference",
    )

    results = solve_mesh(mesh, shelf_width)

    reference_metric = reference_stress_metric(results, mesh)
    reference_metrics[width_index] = reference_metric

    if reference_metric > 0.0:
        reference_stability_numbers[width_index] = (
            loading_scale / reference_metric
        )

    reference_S = reference_stability_numbers[width_index]

    nye_depths[width_index], buck_depths[width_index] = (
        analytic_depths(reference_S)
    )

    zero_depth_stress = opening_stress_metric(
        results,
        bottom_elevation + vertical_sampling_distance,
        shelf_width,
    )

    reference_cells = mesh.num_cells()

    del results
    del mesh
    gc.collect()

    print("Reference stress metric (kPa):", reference_metric / 1e3)
    print("Reference stability number:", reference_S)

    previous_depth = None
    previous_stress = None

    statuses[width_index] = "no_crossing_in_sampled_range"
    save_arrays()

    # --------------------------------------------------------
    # Increase depth until first nonpositive stress
    # --------------------------------------------------------

    for depth_index, depth_fraction in enumerate(depth_fractions):

        print(
            "Shelf width/H = {:.3f}; depth/H = {:.3f}".format(
                width_ratio, depth_fraction
            ),
            flush=True,
        )

        if depth_fraction == 0.0:
            value = zero_depth_stress
            cells = reference_cells

        else:
            mesh = create_mesh(
                depth_fraction * ice_thickness,
                shelf_width,
                mesh_output_prefix,
            )

            results = solve_mesh(mesh, shelf_width)

            value = opening_stress_metric(
                results,
                bottom_elevation
                + depth_fraction * ice_thickness
                + vertical_sampling_distance,
                shelf_width,
            )

            cells = mesh.num_cells()

            del results
            del mesh
            gc.collect()

        sampled_stress[depth_index, width_index] = value
        tetrahedron_counts[depth_index, width_index] = cells

        print("Opening stress metric (kPa):", value / 1e3)

        with open(samples_filename, "a", newline="") as output_file:
            csv.writer(output_file).writerow([
                width_ratio,
                depth_fraction,
                value,
                reference_metric,
                reference_S,
                cells,
            ])

        if value == 0.0:
            steady_depth_fractions[width_index] = depth_fraction
            bracket_lower[width_index] = depth_fraction
            bracket_upper[width_index] = depth_fraction
            statuses[width_index] = "sampled_zero"

        elif value < 0.0:
            if previous_stress is not None and previous_stress > 0.0:
                steady_depth_fractions[width_index] = (
                    previous_depth
                    - previous_stress
                    * (depth_fraction - previous_depth)
                    / (value - previous_stress)
                )

                bracket_lower[width_index] = previous_depth
                bracket_upper[width_index] = depth_fraction
                statuses[width_index] = "first_crossing_interpolated"

            else:
                statuses[width_index] = (
                    "nonpositive_at_smallest_sample_no_bracket"
                )

        save_arrays()

        if value <= 0.0:
            break

        previous_depth = float(depth_fraction)
        previous_stress = float(value)

    with open(summary_filename, "a", newline="") as output_file:
        csv.writer(output_file).writerow([
            width_ratio,
            reference_metric,
            reference_S,
            steady_depth_fractions[width_index],
            steady_depth_fractions[width_index] * ice_thickness,
            bracket_lower[width_index],
            bracket_upper[width_index],
            nye_depths[width_index],
            buck_depths[width_index],
            statuses[width_index],
        ])
    print('_________________________________________')
    print(
        "Estimated steady depth/H:",
        steady_depth_fractions[width_index],
        'Stability number',
        reference_S,
    )
    print("Status:", statuses[width_index])
    print('_________________________________________')


# ------------------------------------------------------------
# Plot steady depth versus width and reference stability
# ------------------------------------------------------------

figure, axes = plt.subplots(
    1, 2,
    figsize=(12.0, 5.0),
    sharey=True,
    constrained_layout=True,
)

# Width plot: reference S need not vary monotonically with width.
axes[0].plot(
    shelf_widths_in_thicknesses,
    steady_depth_fractions,
    "o-",
    color="black",
    label="Computed first zero",
)

axes[0].plot(
    shelf_widths_in_thicknesses,
    nye_depths,
    "-",
    color="gray",
    label="Nye",
)

axes[0].plot(
    shelf_widths_in_thicknesses,
    buck_depths,
    "-.",
    color="gray",
    label="Buck",
)

axes[0].set_xlabel("Full shelf width / ice thickness")
axes[0].set_ylabel("Steady crevasse penetration / ice thickness")
axes[0].set_title("Steady depth versus shelf width")
axes[0].legend()

# Stability plot: use points so separate width branches are
# not misleadingly joined if S is nonmonotonic in width.
valid_S = (
    np.isfinite(reference_stability_numbers)
    & (reference_stability_numbers > 0.0)
)

valid_computed = valid_S & np.isfinite(steady_depth_fractions)

axes[1].scatter(
    reference_stability_numbers[valid_computed],
    steady_depth_fractions[valid_computed],
    color="black",
    label="Computed first zero",
)

if np.any(valid_S):
    S_values = reference_stability_numbers[valid_S]

    if S_values.max() > S_values.min():
        S_curve = np.linspace(S_values.min(), S_values.max(), 300)
    else:
        S_curve = S_values.copy()

    nye_curve = ice_density / (seawater_density * S_curve)

    buck_argument = (
        1.0 - 2.0 * ice_density / (seawater_density * S_curve)
    )

    buck_curve = np.full(S_curve.shape, np.nan)
    valid_buck = buck_argument >= 0.0
    buck_curve[valid_buck] = (
        1.0 - np.sqrt(buck_argument[valid_buck])
    )

    axes[1].plot(S_curve, nye_curve, "-", color="gray", label="Nye")
    axes[1].plot(S_curve, buck_curve, "-.", color="gray", label="Buck")

    for index in np.flatnonzero(valid_computed):
        axes[1].annotate(
            "W/H={:g}".format(shelf_widths_in_thicknesses[index]),
            (
                reference_stability_numbers[index],
                steady_depth_fractions[index],
            ),
            xytext=(4, 4),
            textcoords="offset points",
            fontsize=8,
        )

axes[1].set_xlabel("Uncrevassed reference stability number")
axes[1].set_title("Steady depth versus reference loading")

handles, labels = axes[1].get_legend_handles_labels()
if handles:
    axes[1].legend()

for axis in axes:
    axis.set_ylim(0.0, 1.0)
    axis.spines["top"].set_visible(False)
    axis.spines["right"].set_visible(False)

figure.suptitle(
    "Metric: {}; crevasse width fraction: {:g}\n"
    "Front: {}; outer margin: {}".format(
        stress_metric,
        crevasse_width_fraction,
        front_boundary_condition,
        lateral_boundary_condition,
    )
)

figure.savefig(
    figure_filename,
    dpi=200,
    bbox_inches="tight",
)

print("\nSaved:", samples_filename)
print("Saved:", summary_filename)
print("Saved:", array_filename)
print("Saved:", figure_filename)

plt.show()