"""
Map effective opening stress over crevasse depth-width phase space.

Requires the centerline-symmetric versions of:
    make_mesh_3d.py
    solve_elastic_3d.py

FEniCS Classic; serial execution.

Coordinates:
    x: along flow
    y: cross flow, 0 to width/2
    z: vertical

width is the FULL physical shelf width.

Diagnostics:
    Upper tip:
        sigma_xx_eff just above the upstream-most crevasse
        at y = 0.

    Lateral end:
        sigma_xx_eff just beyond the cross-flow end of that
        crevasse, sampled over its vertical extent.

Positive stress is interpreted as growth under the selected
stress-sign criterion. These are local stress diagnostics,
not stress-intensity-factor calculations.
"""

import csv
import gc

import numpy as np
import matplotlib.pyplot as plt
plt.ion()
plt.close('all')

from make_mesh_3d import create_ice_shelf_mesh
from solve_elastic_3d import solve_elastic_ice_shelf


# ------------------------------------------------------------
# Geometry
# ------------------------------------------------------------

ice_thickness = 400.0

domain_length_in_thicknesses = 8.0
domain_width_in_thicknesses = 8.0

crevasse_spacing_in_thicknesses = 0.25
crevasse_opening = 1.0

length = domain_length_in_thicknesses * ice_thickness
width = domain_width_in_thicknesses * ice_thickness

crevasse_spacing = (
    crevasse_spacing_in_thicknesses * ice_thickness
)

first_crevasse_offset = crevasse_spacing / 2.0


# ------------------------------------------------------------
# Phase-space grid
# ------------------------------------------------------------

# Coarse initial sweep. Change these arrays as needed.
depth_fractions = np.array([0,
    0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8])

width_fractions = np.array([
    0.10, 0.25, 0.40, 0.55, 0.70, 0.85])

# width_fraction = 1.0 can be included, but the lateral-end
# diagnostic is unavailable there: no internal lateral end exists.


# ------------------------------------------------------------
# Mesh
# ------------------------------------------------------------

mesh_size = ice_thickness / 4.0
crevasse_mesh_size = ice_thickness / 8.0

boundary_tolerance = 1.0e-7
mesh_output_prefix = "phase_space_mesh"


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


# ------------------------------------------------------------
# Boundary conditions
# ------------------------------------------------------------

front_boundary_condition = "water_pressure"
lateral_boundary_condition = "fixed"

# Used only for displacement loading.
stability_parameter = 2.0

nominal_strain = (
    ice_density
    * gravity
    * (1.0 - ice_density / seawater_density)
    * ice_thickness
    / (4.0 * shear_modulus * stability_parameter)
)

front_displacement = nominal_strain * length


# ------------------------------------------------------------
# Stress sampling
# ------------------------------------------------------------

# Keep sampling distances fixed throughout the sweep.
vertical_sampling_distance = crevasse_mesh_size / 4.0
lateral_sampling_distance = crevasse_mesh_size / 4.0

number_of_lateral_samples = 21

# Exclude the bottom intersection and upper corner.
lateral_sample_height_fractions = np.linspace(
    0.05,
    0.95,
    number_of_lateral_samples,
)


# ------------------------------------------------------------
# Output
# ------------------------------------------------------------

csv_filename = "crevasse_growth_phase_space.csv"
array_filename = "crevasse_growth_phase_space.npz"
figure_filename = "crevasse_growth_phase_space.png"

# Fixed symmetric color scale in kPa.
# Set to None for automatic scaling.
stress_color_limit_kpa = 200.0


# ------------------------------------------------------------
# Validate parameters
# ------------------------------------------------------------

depth_fractions = np.asarray(depth_fractions, dtype=float)
width_fractions = np.asarray(width_fractions, dtype=float)

if depth_fractions.size < 2 or width_fractions.size < 2:
    raise ValueError(
        "Use at least two depths and two widths for contour plots."
    )

if np.any(np.diff(depth_fractions) <= 0.0):
    raise ValueError("Depth fractions must be strictly increasing.")

if np.any(np.diff(width_fractions) <= 0.0):
    raise ValueError("Width fractions must be strictly increasing.")

if np.any(
    (depth_fractions < 0.0) | (depth_fractions >= 1.0)
):
    raise ValueError("Depth fractions must lie in (0, 1).")

if np.any(
    (width_fractions <= 0.0) | (width_fractions > 1.0)
):
    raise ValueError("Width fractions must lie in (0, 1].")

if min(
    vertical_sampling_distance,
    lateral_sampling_distance,
) <= 0.0:
    raise ValueError("Sampling distances must be positive.")

if (
    np.max(depth_fractions) * ice_thickness
    + vertical_sampling_distance
    >= ice_thickness
):
    raise ValueError(
        "An upper-tip sampling point reaches the upper surface."
    )

candidate_centers = np.arange(
    first_crevasse_offset,
    length,
    crevasse_spacing,
)

crevasse_centers = candidate_centers[
    (candidate_centers > crevasse_opening / 2.0)
    & (candidate_centers < length - crevasse_opening / 2.0)
]

if crevasse_centers.size == 0:
    raise ValueError("No complete crevasses fit inside the domain.")

sample_x = float(crevasse_centers[0])


# ------------------------------------------------------------
# Allocate maps
#
# Rows: depth fractions
# Columns: width fractions
# ------------------------------------------------------------

map_shape = (
    len(depth_fractions),
    len(width_fractions),
)

upper_tip_stress = np.full(map_shape, np.nan)
lateral_minimum_stress = np.full(map_shape, np.nan)
lateral_mean_stress = np.full(map_shape, np.nan)
lateral_maximum_stress = np.full(map_shape, np.nan)

tetrahedron_counts = np.full(map_shape, np.nan)

elastic_energy_map = np.full(map_shape, np.nan)
potential_energy_map = np.full(map_shape, np.nan)

# Uncrevassed diagnostic stability number for each width column.
reference_stability_numbers = np.full(len(width_fractions), np.nan)

def save_arrays():
    """Save completed entries after every successful simulation."""

    np.savez(
        array_filename,
        depth_fractions=depth_fractions,
        width_fractions=width_fractions,
        upper_tip_stress_Pa=upper_tip_stress,
        lateral_minimum_stress_Pa=lateral_minimum_stress,
        lateral_mean_stress_Pa=lateral_mean_stress,
        lateral_maximum_stress_Pa=lateral_maximum_stress,
        tetrahedron_counts=tetrahedron_counts,
        vertical_sampling_distance_m=vertical_sampling_distance,
        lateral_sampling_distance_m=lateral_sampling_distance,
        lateral_sample_height_fractions=(
            lateral_sample_height_fractions
        ),
    )


with open(csv_filename, "w", newline="") as output_file:
    csv.writer(output_file).writerow([
        "depth_fraction",
        "width_fraction",
        "upper_tip_effective_sigma_xx_Pa",
        "lateral_minimum_effective_sigma_xx_Pa",
        "lateral_mean_effective_sigma_xx_Pa",
        "lateral_maximum_effective_sigma_xx_Pa",
        "sample_x_m",
        "upper_sample_z_m",
        "lateral_sample_y_m",
        "vertical_sampling_distance_m",
        "lateral_sampling_distance_m",
        "number_of_tetrahedra",
    ])


# ------------------------------------------------------------
# Run all depth-width combinations
# ------------------------------------------------------------

total_simulations = (
    len(depth_fractions) * len(width_fractions)
)
simulation_number = 0

for width_index, width_fraction in enumerate(width_fractions):

    for depth_index, depth_fraction in enumerate(depth_fractions):

        simulation_number += 1

        crevasse_depth = depth_fraction * ice_thickness
        tip_elevation = bottom_elevation + crevasse_depth

        upper_sample_z = (
            tip_elevation + vertical_sampling_distance
        )

        crevasse_end_y = width_fraction * width / 2.0

        lateral_sample_y = (
            crevasse_end_y + lateral_sampling_distance
        )

        # A lateral sample must be outside the crevasse but inside
        # the physical outer margin.
        lateral_sampling_available = (
            width_fraction < 1.0
            and lateral_sample_y < width / 2.0
        )

        print(
            "\nSimulation {}/{}: depth/H = {:.3f}, width/W = {:.3f}"
            .format(
                simulation_number,
                total_simulations,
                depth_fraction,
                width_fraction,
            ),
            flush=True,
        )

        mesh = create_ice_shelf_mesh(
            length=length,
            width=width,
            ice_thickness=ice_thickness,
            crevasse_spacing=crevasse_spacing,
            crevasse_depth=crevasse_depth,
            mesh_size=mesh_size,
            crevasse_width_fraction=float(width_fraction),
            crevasse_opening=crevasse_opening,
            crevasse_mesh_size=crevasse_mesh_size,
            bottom_elevation=bottom_elevation,
            first_crevasse_offset=first_crevasse_offset,
            output_prefix=mesh_output_prefix,
        )

        number_of_tetrahedra = mesh.num_cells()

        results = solve_elastic_ice_shelf(
            mesh=mesh,
            length=length,
            width=width,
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
        )

        # ------------------------------------------------------------
        # Uncrevassed domain-average stability diagnostic
        # ------------------------------------------------------------

        if depth_fraction == 0.0:

            from dolfin import (
                Measure, Constant, assemble, sym, grad
            )

            displacement = results["displacement"]

            volume_measure = Measure("dx", domain=mesh)

            domain_volume = assemble(
                Constant(1.0) * volume_measure
            )

            strain = sym(grad(displacement))

            mean_strain_xx = assemble(
                strain[0, 0] * volume_measure
            ) / domain_volume

            mean_strain_yy = assemble(
                strain[1, 1] * volume_measure
            ) / domain_volume

            mean_strain_zz = assemble(
                strain[2, 2] * volume_measure
            ) / domain_volume

            # Deviatoric-stress metric: 2*txx + tyy.
            strain_based_metric = (
                2.0 * shear_modulus
                * (2.0 * mean_strain_xx + mean_strain_yy)
            )

            # Independently evaluate sigma_xx - sigma_zz.
            stress_based_metric = assemble(
                (
                    results["stress_xx"]
                    - results["stress_zz"]
                ) * volume_measure
            ) / domain_volume

            loading_scale = (
                ice_density
                * gravity
                * ice_thickness
                * (1.0 - ice_density / seawater_density)
            )

            diagnostic_stability_number = np.nan

            if stress_based_metric > 0.0:
                diagnostic_stability_number = (
                    loading_scale / stress_based_metric
                )

            reference_stability_numbers[width_index] = (
                diagnostic_stability_number
            )

            print("Domain volume (m^3):", domain_volume)
            print("Mean strain xx:", mean_strain_xx)
            print("Mean strain yy:", mean_strain_yy)
            print("Mean strain zz:", mean_strain_zz)

            print(
                "Mean strain trace:",
                mean_strain_xx + mean_strain_yy + mean_strain_zz,
            )

            print(
                "Strain-based 2*txx + tyy (kPa):",
                strain_based_metric / 1.0e3,
            )

            print(
                "Stress-based sigma_xx - sigma_zz (kPa):",
                stress_based_metric / 1.0e3,
            )

            print(
                "Hydrostatic reference metric A/2 (kPa):",
                loading_scale / 2.0e3,
            )

            print(
                "Diagnostic stability number:",
                diagnostic_stability_number,
            )

        elastic_energy_map[depth_index, width_index] = (
            2.0 * results["elastic_energy"])

        potential_energy_map[depth_index, width_index] = (
            2.0 * results["potential_energy"])

        stress_field = results["effective_stress_xx"]

        upper_value = float(
            stress_field(
                sample_x,
                0.0,
                float(upper_sample_z),
            )
        )

        if not np.isfinite(upper_value):
            raise RuntimeError("Non-finite upper-tip stress.")

        minimum_value = np.nan
        mean_value = np.nan
        maximum_value = np.nan

        if lateral_sampling_available:

            lateral_elevations = (
                bottom_elevation
                + lateral_sample_height_fractions * crevasse_depth
            )

            lateral_profile = np.array([
                stress_field(
                    sample_x,
                    float(lateral_sample_y),
                    float(elevation),
                )
                for elevation in lateral_elevations
            ])

            if not np.all(np.isfinite(lateral_profile)):
                raise RuntimeError("Non-finite lateral-end stress.")

            minimum_value = float(np.min(lateral_profile))
            mean_value = float(np.mean(lateral_profile))
            maximum_value = float(np.max(lateral_profile))

        else:
            print(
                "Lateral diagnostic unavailable: no sampling room "
                "beyond the crevasse end.",
                flush=True,
            )

        upper_tip_stress[
            depth_index, width_index
        ] = upper_value

        lateral_minimum_stress[
            depth_index, width_index
        ] = minimum_value

        lateral_mean_stress[
            depth_index, width_index
        ] = mean_value

        lateral_maximum_stress[
            depth_index, width_index
        ] = maximum_value

        tetrahedron_counts[
            depth_index, width_index
        ] = number_of_tetrahedra

        print(
            "Upper-tip stress: {:.3f} kPa".format(
                upper_value / 1.0e3
            )
        )

        if lateral_sampling_available:
            print(
                "Lateral minimum/mean/maximum: "
                "{:.3f}, {:.3f}, {:.3f} kPa".format(
                    minimum_value / 1.0e3,
                    mean_value / 1.0e3,
                    maximum_value / 1.0e3,
                )
            )

        with open(csv_filename, "a", newline="") as output_file:
            csv.writer(output_file).writerow([
                depth_fraction,
                width_fraction,
                upper_value,
                minimum_value,
                mean_value,
                maximum_value,
                sample_x,
                upper_sample_z,
                (
                    lateral_sample_y
                    if lateral_sampling_available else np.nan
                ),
                vertical_sampling_distance,
                lateral_sampling_distance,
                number_of_tetrahedra,
            ])

        save_arrays()

        # Release solution fields before the next simulation.
        del stress_field
        del results
        del mesh
        gc.collect()


# ------------------------------------------------------------
# Plot phase-space stress contours
# ------------------------------------------------------------

width_grid, depth_grid = np.meshgrid(
    width_fractions,
    depth_fractions,
)

maps_kpa = [
    upper_tip_stress / 1.0e3,
    lateral_minimum_stress / 1.0e3,
    lateral_mean_stress / 1.0e3,
]

panel_titles = [
    "Upper-tip stress\nVertical-growth metric",
    "Minimum lateral-end stress\nHorizontal-growth metric",
    "Mean lateral-end stress\nHorizontal-growth metric",
]

if stress_color_limit_kpa is None:
    finite_values = np.concatenate([
        values[np.isfinite(values)]
        for values in maps_kpa
    ])

    color_limit = max(
        float(np.max(np.abs(finite_values))),
        1.0e-6,
    )
else:
    color_limit = float(stress_color_limit_kpa)

    if color_limit <= 0.0:
        raise ValueError("stress_color_limit_kpa must be positive.")

contour_levels = np.linspace(
    -color_limit,
    color_limit,
    41,
)

figure, axes = plt.subplots(
    1,
    3,
    figsize=(15.0, 5.0),
    sharex=True,
    sharey=True,
    constrained_layout=True,
)

for axis, values, title in zip(
    axes,
    maps_kpa,
    panel_titles,
):

    masked_values = np.ma.masked_invalid(values)

    filled_contours = axis.contourf(
        width_grid,
        depth_grid,
        masked_values,
        levels=contour_levels,
        cmap="RdBu_r",
        extend="both",
        corner_mask=False,
    )

    finite_values = values[np.isfinite(values)]

    if (
        finite_values.size > 0
        and np.min(finite_values) < 0.0
        and np.max(finite_values) > 0.0
    ):
        zero_contour = axis.contour(
            width_grid,
            depth_grid,
            masked_values,
            levels=[0.0],
            colors="black",
            linewidths=1.5,
            corner_mask=False,
        )

        axis.clabel(
            zero_contour,
            fmt={0.0: "0"},
            fontsize=9,
        )

    # Mark actual simulated combinations.
    axis.scatter(
        width_grid[np.isfinite(values)],
        depth_grid[np.isfinite(values)],
        s=8,
        color="black",
        alpha=0.5,
    )
   

    axis.set_title(title)
    axis.set_xlabel("Crevasse width / full shelf width")

Nye = 1/reference_stability_numbers*(ice_density/seawater_density)
Buck = 1 - np.sqrt(1 - 2*ice_density/(seawater_density*reference_stability_numbers))
axes[0].set_ylabel("Crevasse penetration / ice thickness")
axes[0].plot(width_fractions, Nye,'-',color='gray')
axes[0].plot(width_fractions, Buck,'-.',color='gray')


colorbar = figure.colorbar(
    filled_contours,
    ax=axes,
    shrink=0.9,
    pad=0.03,
)

colorbar.set_label(
    "Effective along-flow stress (kPa); positive = growth criterion"
)

figure.suptitle(
    "Crevasse depth–width phase space\n"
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

# ------------------------------------------------------------
# Plot energy landscapes
# Rows correspond to depth fractions.
# Columns correspond to width fractions.
# ------------------------------------------------------------

width_grid, depth_grid = np.meshgrid(
    width_fractions,
    depth_fractions,
)

figure, axes = plt.subplots(
    1,
    2,
    figsize=(12.0, 5.0),
    sharex=True,
    sharey=True,
    constrained_layout=True,
)

energy_maps = [
    elastic_energy_map / 1.0e6,
    potential_energy_map / 1.0e6,
]

titles = [
    "Elastic strain energy",
    "Total potential energy",
]

for axis, energy_values, title in zip(
    axes,
    energy_maps,
    titles,
):
    masked_energy = np.ma.masked_invalid(energy_values)

    filled_contours = axis.contourf(
        width_grid,
        depth_grid,
        masked_energy,
        levels=25,
        cmap="viridis",
        corner_mask=False,
    )

    line_contours = axis.contour(
        width_grid,
        depth_grid,
        masked_energy,
        levels=10,
        colors="black",
        linewidths=0.6,
        corner_mask=False,
    )

    axis.clabel(
        line_contours,
        inline=True,
        fontsize=8,
        fmt="%.2g",
    )

    # Show the combinations actually simulated.
    valid = np.isfinite(energy_values)

    axis.scatter(
        width_grid[valid],
        depth_grid[valid],
        color="black",
        s=10,
        alpha=0.5,
    )

    axis.set_title(title)
    axis.set_xlabel("Crevasse width / full shelf width")

    colorbar = figure.colorbar(
        filled_contours,
        ax=axis,
        pad=0.03,
    )
    colorbar.set_label("Energy (MJ)")

axes[0].set_ylabel("Crevasse penetration / ice thickness")

figure.savefig(
    "crevasse_energy_phase_space.png",
    dpi=200,
    bbox_inches="tight",
)

# ------------------------------------------------------------
# Potential-energy driving gradients
# ------------------------------------------------------------

depths_m = depth_fractions * ice_thickness
crevasse_widths_m = width_fractions * width

# np.gradient returns derivatives in array-axis order:
# axis 0 = depth; axis 1 = full crevasse width.
energy_gradient_depth, energy_gradient_width = np.gradient(
    potential_energy_map,
    depths_m,
    crevasse_widths_m,
    edge_order=1,
)

vertical_driving_energy = -energy_gradient_depth
horizontal_driving_energy = -energy_gradient_width

width_grid, depth_grid = np.meshgrid(
    width_fractions,
    depth_fractions,
)

driving_maps = [
    vertical_driving_energy / 1.0e3,
    horizontal_driving_energy / 1.0e3,
]

titles = [
    "Vertical growth driving gradient",
    "Horizontal growth driving gradient",
]

finite_values = np.concatenate([
    values[np.isfinite(values)]
    for values in driving_maps
])

if finite_values.size == 0:
    raise ValueError("No finite energy gradients are available.")

color_limit = max(
    float(np.max(np.abs(finite_values))),
    1.0e-12,
)

levels = np.linspace(-color_limit, color_limit, 41)

gradient_figure, gradient_axes = plt.subplots(
    1,
    2,
    figsize=(12.0, 5.0),
    sharex=True,
    sharey=True,
    constrained_layout=True,
)

for axis, values, title in zip(
    gradient_axes,
    driving_maps,
    titles,
):
    masked_values = np.ma.masked_invalid(values)

    filled_contours = axis.contourf(
        width_grid,
        depth_grid,
        masked_values,
        levels=levels,
        cmap="RdBu_r",
        extend="both",
        corner_mask=False,
    )

    finite = values[np.isfinite(values)]

    if finite.size and np.min(finite) < 0.0 < np.max(finite):
        zero_contour = axis.contour(
            width_grid,
            depth_grid,
            masked_values,
            levels=[0.0],
            colors="black",
            linewidths=1.5,
            corner_mask=False,
        )

        axis.clabel(
            zero_contour,
            fmt={0.0: "0"},
            fontsize=9,
        )

    axis.set_title(title)
    axis.set_xlabel("Crevasse width / full shelf width")

gradient_axes[0].set_ylabel(
    "Crevasse penetration / ice thickness"
)

colorbar = gradient_figure.colorbar(
    filled_contours,
    ax=gradient_axes,
    pad=0.03,
)

colorbar.set_label(
    "Negative potential-energy gradient (kJ/m); positive favors growth"
)

gradient_figure.savefig(
    "crevasse_energy_gradient_phase_space.png",
    dpi=200,
    bbox_inches="tight",
)

plt.show()