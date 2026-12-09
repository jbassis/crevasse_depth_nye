"""
Full-width crevasses: stress versus penetration depth and shelf width.

Requires centerline-symmetric versions of:
    make_mesh_3d.py
    solve_elastic_3d.py

The mesher must support crevasse_depth = 0.

width always means FULL physical shelf width.
The computational domain is 0 <= y <= width/2.

Three opening-stress metrics:
1. Upstream-most crevasse at the centerline.
2. Average over all crevasses at the centerline.
3. Average across the upper fronts of all crevasses.

Reference stability numbers are calculated from an uncrevassed
solution for EACH shelf width.

No energy or lateral-end diagnostics are used.
"""

import csv
import gc

import numpy as np
import matplotlib.pyplot as plt

from dolfin import Measure, Constant, assemble
from matplotlib.lines import Line2D

from make_mesh_3d import create_ice_shelf_mesh
from solve_elastic_3d import solve_elastic_ice_shelf

plt.ion()
plt.close("all")


# ------------------------------------------------------------
# Geometry and sweep
# ------------------------------------------------------------

ice_thickness = 400.0

domain_length_in_thicknesses = 6.0
crevasse_spacing_in_thicknesses = 0.5
crevasse_opening = 1.0

length = domain_length_in_thicknesses * ice_thickness
crevasse_spacing = (
    crevasse_spacing_in_thicknesses * ice_thickness
)
first_crevasse_offset = crevasse_spacing / 2.0

# FULL shelf widths, normalized by thickness.
shelf_widths_in_thicknesses = np.array([2.0, 4.0, 8.0, 16.0, 32])

depth_fractions = np.array([0.0, 0.1, 0.2, 0.3,0.4,0.5,0.6, 0.7,0.8])

crevasse_width_fraction = 1.0


# ------------------------------------------------------------
# Mesh and sampling
# ------------------------------------------------------------

mesh_size = ice_thickness / 4.0
crevasse_mesh_size = ice_thickness / 8.0

boundary_tolerance = 1.0e-7
vertical_sampling_distance = crevasse_mesh_size / 4.0

number_of_reference_vertical_samples = 101
number_of_cross_flow_samples = 31

reference_surface_offset = 1.0e-6 * ice_thickness
mesh_output_prefix = "full_width_crevasse_sweep_mesh"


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

# Used only for displacement loading at the front.
stability_parameter = 2.0

nominal_strain = loading_scale / (
    4.0 * shear_modulus * stability_parameter
)

front_displacement = nominal_strain * length

# Centerline amplitude of your parabolic upstream displacement.
# Assumes your solver accepts back_displacement.
back_displacement = 0.0


# ------------------------------------------------------------
# Output
# ------------------------------------------------------------

csv_filename = "full_width_crevasse_stress.csv"
array_filename = "full_width_crevasse_stress.npz"
figure_filename = "full_width_crevasse_stress.png"

stress_color_limit_kpa = 200.0  # None for automatic scaling.


# ------------------------------------------------------------
# Validation
# ------------------------------------------------------------

depth_fractions = np.asarray(depth_fractions, dtype=float)
shelf_widths_in_thicknesses = np.asarray(
    shelf_widths_in_thicknesses, dtype=float
)

if min(len(depth_fractions), len(shelf_widths_in_thicknesses)) < 2:
    raise ValueError("At least two depths and shelf widths are required.")

if np.any(np.diff(depth_fractions) <= 0.0):
    raise ValueError("Depth fractions must be strictly increasing.")

if np.any(np.diff(shelf_widths_in_thicknesses) <= 0.0):
    raise ValueError("Shelf widths must be strictly increasing.")

if np.any((depth_fractions < 0.0) | (depth_fractions >= 1.0)):
    raise ValueError("Depth fractions must lie in [0, 1).")

if np.any(shelf_widths_in_thicknesses <= 0.0):
    raise ValueError("Shelf widths must be positive.")

if min(
    number_of_reference_vertical_samples,
    number_of_cross_flow_samples,
) < 2:
    raise ValueError("Use at least two samples per direction.")

sampling_elevations = (
    bottom_elevation
    + depth_fractions * ice_thickness
    + vertical_sampling_distance
)

if (
    vertical_sampling_distance <= 0.0
    or np.any(sampling_elevations >= surface_elevation)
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

number_of_crevasses = len(crevasse_centers)

reference_elevations = np.linspace(
    bottom_elevation + reference_surface_offset,
    surface_elevation - reference_surface_offset,
    number_of_reference_vertical_samples,
)

print("Crevasse centers (m):", crevasse_centers)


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


def sample_centerlines(field, elevation):
    return np.array([
        float(field(float(x), 0.0, float(elevation)))
        for x in crevasse_centers
    ])


def sample_front_means(field, elevation, shelf_width):
    # Midpoint quadrature across the entire half-front.
    # Excludes the exact symmetry and outer-margin endpoints.
    y_positions = (
        (np.arange(number_of_cross_flow_samples) + 0.5)
        / number_of_cross_flow_samples
        * shelf_width / 2.0
    )

    return np.array([
        np.mean([
            float(field(float(x), float(y), float(elevation)))
            for y in y_positions
        ])
        for x in crevasse_centers
    ])


def stability_from_metric(metric):
    if np.isfinite(metric) and metric > 0.0:
        return loading_scale / metric
    return np.nan


def reference_diagnostics(results, mesh):
    column_metrics = np.empty(number_of_crevasses)

    for index, x in enumerate(crevasse_centers):
        profile = np.array([
            float(
                results["stress_xx"](float(x), 0.0, float(z))
                - results["stress_zz"](float(x), 0.0, float(z))
            )
            for z in reference_elevations
        ])

        if not np.all(np.isfinite(profile)):
            raise RuntimeError("Non-finite reference column metric.")

        column_metrics[index] = np.mean(
            0.5 * (profile[:-1] + profile[1:])
        )

    dx = Measure("dx", domain=mesh)
    volume = assemble(Constant(1.0) * dx)

    global_metric = assemble(
        (results["stress_xx"] - results["stress_zz"]) * dx
    ) / volume

    metrics = np.array([
        column_metrics[0],
        np.mean(column_metrics),
        global_metric,
    ])

    stability_numbers = np.array([
        stability_from_metric(value) for value in metrics
    ])

    return metrics, stability_numbers, column_metrics


def analytic_depths(stability_numbers):
    nye = np.full(stability_numbers.shape, np.nan)
    buck = np.full(stability_numbers.shape, np.nan)

    valid = (
        np.isfinite(stability_numbers)
        & (stability_numbers > 0.0)
    )

    nye[valid] = (
        ice_density
        / (seawater_density * stability_numbers[valid])
    )

    argument = np.full(stability_numbers.shape, np.nan)
    argument[valid] = 1.0 - (
        2.0 * ice_density
        / (seawater_density * stability_numbers[valid])
    )

    buck_valid = valid & (argument >= 0.0)
    buck[buck_valid] = 1.0 - np.sqrt(argument[buck_valid])

    return nye, buck


# ------------------------------------------------------------
# Allocate outputs
#
# Stress maps: rows = depth; columns = shelf width.
# Reference arrays: rows = metric; columns = shelf width.
# ------------------------------------------------------------

map_shape = (
    len(depth_fractions),
    len(shelf_widths_in_thicknesses),
)

local_stress = np.full(map_shape, np.nan)
centerline_average_stress = np.full(map_shape, np.nan)
front_average_stress = np.full(map_shape, np.nan)

reference_stability_numbers = np.full(
    (3, len(shelf_widths_in_thicknesses)), np.nan
)

reference_stress_metrics = np.full_like(
    reference_stability_numbers, np.nan
)

reference_column_metrics = np.full(
    (len(shelf_widths_in_thicknesses), number_of_crevasses),
    np.nan,
)

tetrahedron_counts = np.full(map_shape, np.nan)


def save_arrays():
    np.savez(
        array_filename,
        depth_fractions=depth_fractions,
        shelf_widths_in_thicknesses=shelf_widths_in_thicknesses,
        shelf_widths_m=(
            shelf_widths_in_thicknesses * ice_thickness
        ),
        crevasse_centers_m=crevasse_centers,
        local_stress_Pa=local_stress,
        centerline_average_stress_Pa=centerline_average_stress,
        front_average_stress_Pa=front_average_stress,
        local_reference_S=reference_stability_numbers[0],
        centerline_reference_S=reference_stability_numbers[1],
        global_reference_S=reference_stability_numbers[2],
        reference_stress_metrics_Pa=reference_stress_metrics,
        reference_column_metrics_Pa=reference_column_metrics,
        tetrahedron_counts=tetrahedron_counts,
        vertical_sampling_distance_m=vertical_sampling_distance,
    )


with open(csv_filename, "w", newline="") as output_file:
    csv.writer(output_file).writerow([
        "shelf_width_over_H",
        "shelf_width_m",
        "depth_fraction",
        "local_effective_sigma_xx_Pa",
        "centerline_average_effective_sigma_xx_Pa",
        "front_average_effective_sigma_xx_Pa",
        "local_reference_S",
        "centerline_reference_S",
        "global_reference_S",
        "number_of_tetrahedra",
    ])


# ------------------------------------------------------------
# Sweep shelf widths and depths
# ------------------------------------------------------------

for width_index, width_ratio in enumerate(
    shelf_widths_in_thicknesses
):
    shelf_width = float(width_ratio * ice_thickness)

    print(
        "\nUncrevassed reference: shelf width/H =",
        width_ratio,
        flush=True,
    )

    reference_mesh = create_mesh(
        0.0,
        shelf_width,
        "full_width_uncrevassed_reference",
    )

    reference_results = solve_mesh(reference_mesh, shelf_width)

    metrics, stability_values, columns = reference_diagnostics(
        reference_results, reference_mesh
    )

    reference_stress_metrics[:, width_index] = metrics
    reference_stability_numbers[:, width_index] = stability_values
    reference_column_metrics[width_index, :] = columns

    print(
        "Local / centerline-average / global reference S:",
        stability_values,
    )

    zero_elevation = bottom_elevation + vertical_sampling_distance

    zero_center_values = sample_centerlines(
        reference_results["effective_stress_xx"], zero_elevation
    )

    zero_front_means = sample_front_means(
        reference_results["effective_stress_xx"],
        zero_elevation,
        shelf_width,
    )

    reference_cells = reference_mesh.num_cells()

    del reference_results
    del reference_mesh
    gc.collect()

    save_arrays()

    for depth_index, depth_fraction in enumerate(depth_fractions):
        elevation = float(sampling_elevations[depth_index])

        print(
            "\nShelf width/H = {:.3f}; depth/H = {:.3f}".format(
                width_ratio, depth_fraction
            ),
            flush=True,
        )

        if depth_fraction == 0.0:
            center_values = zero_center_values.copy()
            front_means = zero_front_means.copy()
            cells = reference_cells

        else:
            mesh = create_mesh(
                depth_fraction * ice_thickness,
                shelf_width,
                mesh_output_prefix,
            )

            cells = mesh.num_cells()
            results = solve_mesh(mesh, shelf_width)

            center_values = sample_centerlines(
                results["effective_stress_xx"], elevation
            )

            front_means = sample_front_means(
                results["effective_stress_xx"],
                elevation,
                shelf_width,
            )

            del results
            del mesh
            gc.collect()

        if not (
            np.all(np.isfinite(center_values))
            and np.all(np.isfinite(front_means))
        ):
            raise RuntimeError("Non-finite opening-stress samples.")

        values = np.array([
            center_values[0],
            np.mean(center_values),
            np.mean(front_means),
        ])

        local_stress[depth_index, width_index] = values[0]
        centerline_average_stress[
            depth_index, width_index
        ] = values[1]
        front_average_stress[
            depth_index, width_index
        ] = values[2]

        tetrahedron_counts[depth_index, width_index] = cells

        print("Three stress metrics (kPa):", values / 1.0e3)

        with open(csv_filename, "a", newline="") as output_file:
            csv.writer(output_file).writerow([
                width_ratio,
                shelf_width,
                depth_fraction,
                *values,
                *stability_values,
                cells,
            ])

        save_arrays()


# ------------------------------------------------------------
# Plot three panels
# ------------------------------------------------------------

width_grid, depth_grid = np.meshgrid(
    shelf_widths_in_thicknesses,
    depth_fractions,
)

stress_maps = [
    local_stress / 1.0e3,
    centerline_average_stress / 1.0e3,
    front_average_stress / 1.0e3,
]

titles = [
    "Local centerline stress\nLocal column-average reference S",
    "Array-average centerline stress\nArray column-average reference S",
    "Array-average front stress\nDomain-average reference S",
]

if stress_color_limit_kpa is None:
    finite_values = np.concatenate([
        values[np.isfinite(values)] for values in stress_maps
    ])
    color_limit = max(np.max(np.abs(finite_values)), 1.0e-6)
else:
    color_limit = float(stress_color_limit_kpa)

if color_limit <= 0.0:
    raise ValueError("Stress color limit must be positive.")

levels = np.linspace(-color_limit, color_limit, 41)

figure, axes = plt.subplots(
    1, 3,
    figsize=(17.0, 5.5),
    sharex=True,
    sharey=True,
    constrained_layout=True,
)

for metric_index, (axis, stresses, title) in enumerate(
    zip(axes, stress_maps, titles)
):
    filled = axis.contourf(
        width_grid,
        depth_grid,
        np.ma.masked_invalid(stresses),
        levels=levels,
        cmap="RdBu_r",
        extend="both",
        corner_mask=False,
    )

    finite = stresses[np.isfinite(stresses)]

    if finite.size and np.min(finite) < 0.0 < np.max(finite):
        axis.contour(
            width_grid,
            depth_grid,
            np.ma.masked_invalid(stresses),
            levels=[0.0],
            colors="black",
            linewidths=1.8,
            corner_mask=False,
        )

    nye, buck = analytic_depths(
        reference_stability_numbers[metric_index]
    )

    axis.plot(
        shelf_widths_in_thicknesses,
        nye,
        color="gray",
        linestyle="-",
        linewidth=1.8,
    )

    axis.plot(
        shelf_widths_in_thicknesses,
        buck,
        color="gray",
        linestyle="-.",
        linewidth=1.8,
    )

    valid = np.isfinite(stresses)
    axis.scatter(
        width_grid[valid],
        depth_grid[valid],
        color="black",
        s=8,
        alpha=0.4,
    )

    axis.set_title(title, fontsize=11)
    axis.set_xlabel("Full shelf width / ice thickness")
    axis.set_xlim(
        shelf_widths_in_thicknesses.min(),
        shelf_widths_in_thicknesses.max(),
    )
    axis.set_ylim(depth_fractions.min(), depth_fractions.max())

    axis.legend(
        handles=[
            Line2D(
                [0], [0], color="black", linestyle="-",
                label="Computed zero stress",
            ),
            Line2D(
                [0], [0], color="gray", linestyle="-",
                label="Nye",
            ),
            Line2D(
                [0], [0], color="gray", linestyle="-.",
                label="Buck",
            ),
        ],
        fontsize=9,
    )

axes[0].set_ylabel("Crevasse penetration / ice thickness")

colorbar = figure.colorbar(
    filled, ax=axes, shrink=0.9, pad=0.03
)
colorbar.set_label("Effective along-flow stress (kPa)")

figure.suptitle(
    "Full-width crevasses\n"
    "Front: {}; outer margin: {}".format(
        front_boundary_condition,
        lateral_boundary_condition,
    )
)

figure.savefig(
    figure_filename,
    dpi=200,
    bbox_inches="tight",
)

print("\nSaved:", csv_filename)
print("Saved:", array_filename)
print("Saved:", figure_filename)

plt.show()