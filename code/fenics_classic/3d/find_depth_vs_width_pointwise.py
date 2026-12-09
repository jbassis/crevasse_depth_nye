"""
Pointwise steady crevasse depth versus local reference stability.

Requires centerline-symmetric versions of:
    make_mesh_3d.py
    solve_elastic_3d.py

The mesher must support crevasse_depth = 0.
The solver must accept back_displacement and return:
    effective_stress_xx
    stress_xx
    stress_zz

At each prospective front position (x_i, y_j):
    Reference S is calculated from a vertical column average
    in the uncrevassed solution.

    Opening stress is sampled a fixed distance above the tip
    during the crevasse-depth sweep.

    The first positive-to-negative crossing is interpolated.

Each simulation imposes the SAME depth on all crevasses.
The inferred pointwise depths are diagnostics, not a solved
nonuniform crack-front geometry.

Intended for serial execution.
"""

import csv
import gc

import numpy as np
import matplotlib.pyplot as plt

from make_mesh_3d import create_ice_shelf_mesh
from solve_elastic_3d import solve_elastic_ice_shelf

plt.ion()
plt.close("all")


# ------------------------------------------------------------
# Geometry and sweep
# ------------------------------------------------------------

ice_thickness = 400.0

domain_length_in_thicknesses = 8.0
crevasse_spacing_in_thicknesses = 0.25

crevasse_opening = 1.0
crevasse_width_fraction = 1.0

length = domain_length_in_thicknesses * ice_thickness

crevasse_spacing = (
    crevasse_spacing_in_thicknesses * ice_thickness
)

first_crevasse_offset = crevasse_spacing / 2.0

# Single width:
shelf_widths_in_thicknesses = np.array([8.0])

# Multiple widths:
# shelf_widths_in_thicknesses = np.array([2.0, 4.0, 8.0, 16.0, 32.0])

depth_fractions = np.array([
    0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8
])


# ------------------------------------------------------------
# Mesh and sampling
# ------------------------------------------------------------

mesh_size = ice_thickness / 4.0
crevasse_mesh_size = ice_thickness / 8.0

boundary_tolerance = 1.0e-7
vertical_sampling_distance = crevasse_mesh_size / 4.0

number_of_reference_vertical_samples = 101
reference_surface_offset = 1.0e-6 * ice_thickness

# Cross-flow positions as fractions of the HALF crevasse span.
# 0 is the centerline; 1 is the lateral termination/outer margin.
# Avoid the exact endpoint.
front_sample_fractions = np.array([
    0.0, 0.10, 0.25, 0.40, 0.55, 0.70, 0.85, 0.95
])

mesh_output_prefix = "pointwise_depth_mesh"


# ------------------------------------------------------------
# Material properties and flotation
# ------------------------------------------------------------

ice_density = 910.0
seawater_density = 1020.0
gravity = 9.81

youngs_modulus = 1.0e9
poissons_ratio = 0.5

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

# Centerline amplitude of parabolic upstream displacement.
back_displacement = 0.0


# ------------------------------------------------------------
# Output
# ------------------------------------------------------------

array_filename = "pointwise_steady_depth.npz"
samples_filename = "pointwise_steady_depth_samples.csv"
summary_filename = "pointwise_steady_depth_summary.csv"
figure_filename = "pointwise_steady_depth.png"


# ------------------------------------------------------------
# Validate inputs
# ------------------------------------------------------------

depth_fractions = np.asarray(depth_fractions, dtype=float)
shelf_widths_in_thicknesses = np.asarray(
    shelf_widths_in_thicknesses, dtype=float
)
front_sample_fractions = np.asarray(
    front_sample_fractions, dtype=float
)

if depth_fractions.size < 2 or depth_fractions[0] != 0.0:
    raise ValueError(
        "Use at least two depths, starting at zero."
    )

if np.any(np.diff(depth_fractions) <= 0.0):
    raise ValueError("Depth fractions must be increasing.")

if np.any((depth_fractions < 0.0) | (depth_fractions >= 1.0)):
    raise ValueError("Depth fractions must lie in [0, 1).")

if (
    shelf_widths_in_thicknesses.size == 0
    or np.any(shelf_widths_in_thicknesses <= 0.0)
    or np.any(np.diff(shelf_widths_in_thicknesses) <= 0.0)
):
    raise ValueError("Use one or more positive, increasing widths.")

if not 0.0 < crevasse_width_fraction <= 1.0:
    raise ValueError("crevasse_width_fraction must lie in (0, 1].")

if (
    front_sample_fractions.size == 0
    or np.any(front_sample_fractions < 0.0)
    or np.any(front_sample_fractions >= 1.0)
    or np.any(np.diff(front_sample_fractions) <= 0.0)
):
    raise ValueError(
        "Front sampling fractions must be increasing and lie in [0, 1)."
    )

if number_of_reference_vertical_samples < 2:
    raise ValueError("Use at least two reference vertical samples.")

if (
    vertical_sampling_distance <= 0.0
    or depth_fractions.max() * ice_thickness
    + vertical_sampling_distance >= ice_thickness
):
    raise ValueError("Invalid above-tip sampling distance.")

crevasse_centers = np.arange(
    first_crevasse_offset, length, crevasse_spacing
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


# ------------------------------------------------------------
# Sampling grid and output arrays
# ------------------------------------------------------------

number_of_widths = len(shelf_widths_in_thicknesses)
number_of_depths = len(depth_fractions)
number_of_crevasses = len(crevasse_centers)
number_of_front_points = len(front_sample_fractions)

point_shape = (
    number_of_widths,
    number_of_crevasses,
    number_of_front_points,
)

reference_metrics = np.full(point_shape, np.nan)
reference_S = np.full(point_shape, np.nan)

steady_depths = np.full(point_shape, np.nan)
bracket_lower = np.full(point_shape, np.nan)
bracket_upper = np.full(point_shape, np.nan)

statuses = np.full(point_shape, "not_run", dtype="U64")

# Array order: width, depth, crevasse, cross-flow point.
sampled_stress = np.full(
    (
        number_of_widths,
        number_of_depths,
        number_of_crevasses,
        number_of_front_points,
    ),
    np.nan,
)

sample_y_positions = np.full(
    (number_of_widths, number_of_front_points),
    np.nan,
)

tetrahedron_counts = np.full(
    (number_of_widths, number_of_depths),
    np.nan,
)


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


def sample_points(field, y_positions, elevation):
    values = np.array([
        [
            float(field(float(x), float(y), float(elevation)))
            for y in y_positions
        ]
        for x in crevasse_centers
    ])

    if not np.all(np.isfinite(values)):
        raise RuntimeError("Non-finite sampled field.")

    return values


def calculate_reference_metrics(results, y_positions):
    metrics = np.empty(
        (number_of_crevasses, number_of_front_points)
    )

    xx = results["stress_xx"]
    zz = results["stress_zz"]

    for crevasse_index, x in enumerate(crevasse_centers):
        for point_index, y in enumerate(y_positions):

            profile = np.array([
                float(
                    xx(float(x), float(y), float(z))
                    - zz(float(x), float(y), float(z))
                )
                for z in reference_elevations
            ])

            if not np.all(np.isfinite(profile)):
                raise RuntimeError("Non-finite reference column.")

            # Trapezoidal column average for uniform vertical samples.
            metrics[crevasse_index, point_index] = np.mean(
                0.5 * (profile[:-1] + profile[1:])
            )

    return metrics


def save_arrays():
    np.savez(
        array_filename,
        shelf_widths_in_thicknesses=shelf_widths_in_thicknesses,
        depth_fractions=depth_fractions,
        crevasse_centers_m=crevasse_centers,
        front_sample_fractions=front_sample_fractions,
        sample_y_positions_m=sample_y_positions,
        reference_stress_metrics_Pa=reference_metrics,
        reference_stability_numbers=reference_S,
        sampled_stress_Pa=sampled_stress,
        steady_depth_fractions=steady_depths,
        steady_depths_m=steady_depths * ice_thickness,
        bracket_lower=bracket_lower,
        bracket_upper=bracket_upper,
        statuses=statuses,
        tetrahedron_counts=tetrahedron_counts,
        crevasse_width_fraction=crevasse_width_fraction,
        vertical_sampling_distance_m=vertical_sampling_distance,
    )


def write_sample_rows(width_index, depth_index, values, cells):
    with open(samples_filename, "a", newline="") as output_file:
        writer = csv.writer(output_file)

        for i, x in enumerate(crevasse_centers):
            for j, fraction in enumerate(front_sample_fractions):
                writer.writerow([
                    shelf_widths_in_thicknesses[width_index],
                    depth_fractions[depth_index],
                    i,
                    x,
                    fraction,
                    sample_y_positions[width_index, j],
                    values[i, j],
                    reference_metrics[width_index, i, j],
                    reference_S[width_index, i, j],
                    cells,
                ])


# ------------------------------------------------------------
# Initialize files
# ------------------------------------------------------------

with open(samples_filename, "w", newline="") as output_file:
    csv.writer(output_file).writerow([
        "shelf_width_over_H",
        "depth_fraction",
        "crevasse_index",
        "crevasse_x_m",
        "fraction_of_half_front_span",
        "sample_y_m",
        "effective_sigma_xx_Pa",
        "reference_column_stress_metric_Pa",
        "reference_stability_number",
        "number_of_tetrahedra",
    ])

with open(summary_filename, "w", newline="") as output_file:
    csv.writer(output_file).writerow([
        "shelf_width_over_H",
        "crevasse_index",
        "crevasse_x_m",
        "fraction_of_half_front_span",
        "sample_y_m",
        "reference_column_stress_metric_Pa",
        "reference_stability_number",
        "steady_depth_fraction",
        "steady_depth_m",
        "bracket_lower",
        "bracket_upper",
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

    half_front_span = (
        crevasse_width_fraction * shelf_width / 2.0
    )

    y_positions = front_sample_fractions * half_front_span
    sample_y_positions[width_index, :] = y_positions

    print(
        "\nUncrevassed reference: shelf width/H =",
        width_ratio,
        flush=True,
    )

    mesh = create_mesh(
        0.0,
        shelf_width,
        "pointwise_uncrevassed_reference",
    )

    results = solve_mesh(mesh, shelf_width)

    metrics = calculate_reference_metrics(results, y_positions)
    reference_metrics[width_index, :, :] = metrics

    positive_reference = metrics > 0.0

    width_S = np.full(metrics.shape, np.nan)
    width_S[positive_reference] = (
        loading_scale / metrics[positive_reference]
    )

    reference_S[width_index, :, :] = width_S

    zero_stress = sample_points(
        results["effective_stress_xx"],
        y_positions,
        bottom_elevation + vertical_sampling_distance,
    )

    reference_cells = mesh.num_cells()

    del results
    del mesh
    gc.collect()

    sampled_stress[width_index, 0, :, :] = zero_stress
    tetrahedron_counts[width_index, 0] = reference_cells

    write_sample_rows(width_index, 0, zero_stress, reference_cells)

    width_status = np.full(
        metrics.shape, "unresolved", dtype="U64"
    )

    already_negative = zero_stress < 0.0
    exactly_zero = zero_stress == 0.0

    width_status[already_negative] = (
        "negative_at_zero_depth_no_bracket"
    )

    width_status[exactly_zero] = "zero_at_zero_depth_background"

    # Zero-depth values are background samples, not actual tip roots.
    # Do not assign a steady penetration to those points.
    active = zero_stress > 0.0

    statuses[width_index, :, :] = width_status

    previous_depth = 0.0
    previous_stress = zero_stress.copy()

    save_arrays()

    # --------------------------------------------------------
    # Sweep depth until every point is resolved
    # --------------------------------------------------------

    for depth_index in range(1, number_of_depths):

        if not np.any(active):
            print("No unresolved sampling points remain.", flush=True)
            break

        depth_fraction = float(depth_fractions[depth_index])

        print(
            "Shelf width/H={:.3f}; depth/H={:.3f}; "
            "unresolved points={}".format(
                width_ratio,
                depth_fraction,
                np.count_nonzero(active),
            ),
            flush=True,
        )

        mesh = create_mesh(
            depth_fraction * ice_thickness,
            shelf_width,
            mesh_output_prefix,
        )

        results = solve_mesh(mesh, shelf_width)

        current_stress = sample_points(
            results["effective_stress_xx"],
            y_positions,
            bottom_elevation
            + depth_fraction * ice_thickness
            + vertical_sampling_distance,
        )

        cells = mesh.num_cells()

        del results
        del mesh
        gc.collect()

        sampled_stress[
            width_index, depth_index, :, :
        ] = current_stress

        tetrahedron_counts[width_index, depth_index] = cells

        write_sample_rows(
            width_index, depth_index, current_stress, cells
        )

        sampled_zero = active & (current_stress == 0.0)

        steady_depths[width_index][sampled_zero] = depth_fraction
        bracket_lower[width_index][sampled_zero] = depth_fraction
        bracket_upper[width_index][sampled_zero] = depth_fraction
        width_status[sampled_zero] = "sampled_zero"

        crossed = active & (current_stress < 0.0)

        if np.any(crossed):
            interpolated_depths = (
                previous_depth
                - previous_stress[crossed]
                * (depth_fraction - previous_depth)
                / (
                    current_stress[crossed]
                    - previous_stress[crossed]
                )
            )

            steady_depths[width_index][crossed] = interpolated_depths
            bracket_lower[width_index][crossed] = previous_depth
            bracket_upper[width_index][crossed] = depth_fraction

            width_status[crossed] = "first_crossing_interpolated"

        active[sampled_zero | crossed] = False

        statuses[width_index, :, :] = width_status

        previous_stress = current_stress.copy()
        previous_depth = depth_fraction

        save_arrays()

    width_status[active] = "no_crossing_in_sampled_range"
    statuses[width_index, :, :] = width_status

    with open(summary_filename, "a", newline="") as output_file:
        writer = csv.writer(output_file)

        for i, x in enumerate(crevasse_centers):
            for j, fraction in enumerate(front_sample_fractions):
                writer.writerow([
                    width_ratio,
                    i,
                    x,
                    fraction,
                    y_positions[j],
                    metrics[i, j],
                    width_S[i, j],
                    steady_depths[width_index, i, j],
                    steady_depths[width_index, i, j] * ice_thickness,
                    bracket_lower[width_index, i, j],
                    bracket_upper[width_index, i, j],
                    width_status[i, j],
                ])

    print(
        "Points with inferred steady depth:",
        np.count_nonzero(
            np.isfinite(steady_depths[width_index])
        ),
    )

    save_arrays()


# ------------------------------------------------------------
# Plot
# Left: steady penetration versus reference S.
# Right: sampled stress versus penetration.
# Shelf widths are not labeled.
# ------------------------------------------------------------

figure, axes = plt.subplots(
    1,
    2,
    figsize=(12.0, 5.0),
    constrained_layout=True,
)

valid_reference = (
    np.isfinite(reference_S) & (reference_S > 0.0)
)

valid_roots = (
    valid_reference & np.isfinite(steady_depths)
)

axes[0].scatter(
    reference_S[valid_roots],
    steady_depths[valid_roots],
    color="black",
    s=20,
    alpha=0.65,
    label="Computed first zero",
)

if np.any(valid_reference):
    available_S = reference_S[valid_reference]

    lower_S = float(np.min(available_S))
    upper_S = float(np.max(available_S))

    if upper_S > lower_S:
        model_S = np.linspace(lower_S, upper_S, 500)
    else:
        model_S = np.array([lower_S])

    nye = ice_density / (seawater_density * model_S)

    buck_argument = (
        1.0
        - 2.0 * ice_density
        / (seawater_density * model_S)
    )

    buck = np.full(model_S.shape, np.nan)
    valid_buck = buck_argument >= 0.0

    buck[valid_buck] = (
        1.0 - np.sqrt(buck_argument[valid_buck])
    )

    axes[0].plot(
        model_S,
        nye,
        color="gray",
        linestyle="-",
        label="Nye",
    )

    axes[0].plot(
        model_S,
        buck,
        color="gray",
        linestyle="-.",
        label="Buck",
    )

axes[0].set_xlabel("Local column-average reference stability number")
axes[0].set_ylabel("Inferred crevasse penetration / ice thickness")
axes[0].set_ylim(0.0, 1.0)
axes[0].set_title("Pointwise steady-depth comparison")
axes[0].legend()

# Show sampled stress curves up to each point's first crossing.
for width_index in range(number_of_widths):
    for i in range(number_of_crevasses):
        for j in range(number_of_front_points):

            values = sampled_stress[width_index, :, i, j]
            valid = np.isfinite(values)

            if not np.any(valid):
                continue

            root_upper = bracket_upper[width_index, i, j]

            if np.isfinite(root_upper):
                valid &= depth_fractions <= root_upper

            axes[1].plot(
                depth_fractions[valid],
                values[valid] / 1.0e3,
                color="black",
                linewidth=0.7,
                alpha=0.15,
            )

axes[1].axhline(0.0, color="gray", linewidth=1.0)

axes[1].set_xlabel("Crevasse penetration / ice thickness")
axes[1].set_ylabel("Effective along-flow stress above tip (kPa)")
axes[1].set_title("Pointwise stress curves")
axes[1].set_xlim(depth_fractions.min(), depth_fractions.max())

for axis in axes:
    axis.spines["top"].set_visible(False)
    axis.spines["right"].set_visible(False)

figure.savefig(
    figure_filename,
    dpi=200,
    bbox_inches="tight",
)

print("\nSaved:", samples_filename)
print("Saved:", summary_filename)
print("Saved:", array_filename)
print("Saved:", figure_filename)

print(
    "Resolved depths with nonpositive reference loading:",
    np.count_nonzero(
        np.isfinite(steady_depths) & ~valid_reference
    ),
)

plt.show()