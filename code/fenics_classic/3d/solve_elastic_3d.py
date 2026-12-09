"""
Centerline-symmetric 3D incompressible elastic ice-shelf solver.

FEniCS Classic; CG1 pressure / CG2 displacement.

Coordinates:
    x: 0 to length
    y: 0 to width/2
    z: vertical

width is the FULL physical shelf width.

Boundary conditions:
    Upstream:
        u_x = 0 only.

    Centerline, y = 0:
        u_y = 0; zero tangential traction.

    Calving front:
        "water_pressure": hydrostatic ocean traction.
        "displacement": prescribed u_x.

    Outer margin, y = width/2:
        "fixed": all displacement components zero.
        "free_slip": u_y = 0; zero tangential traction.
        "ocean_pressure": hydrostatic ocean traction.

Upper/lower restoring terms match the supplied full-domain solver.
"""

import numpy as np

from dolfin import *


def project_locally(expression, function_space):
    """
    Element-local L2 projection into a discontinuous space.

    Use for DG scalar or tensor spaces, not continuous CG spaces.
    """

    trial = TrialFunction(function_space)
    test = TestFunction(function_space)

    integration_measure = Measure(
        "dx",
        domain=function_space.mesh(),
    )

    bilinear_form = inner(trial, test) * integration_measure
    linear_form = inner(expression, test) * integration_measure

    local_solver = LocalSolver(
        bilinear_form,
        linear_form,
    )
    local_solver.factorize()

    projected_field = Function(function_space)
    local_solver.solve_local_rhs(projected_field)

    return projected_field


def solve_elastic_ice_shelf(
    mesh,
    length,
    width,
    surface_elevation,
    shear_modulus,
    front_boundary_condition="water_pressure",
    front_displacement=None,
    lateral_boundary_condition="free_slip",
    sea_level=0.0,
    boundary_tolerance=1.0e-7,
    ice_density=910.0,
    seawater_density=1020.0,
    gravity=9.81,
    back_displacement=0.0
):
    """
    Return displacement, pressure, stresses, energies, and markers.

    Energy keys report HALF-domain integrals.
    Multiply by two for the corresponding symmetric full domain.

    Centerline symmetry removes rigid cross-flow translation;
    no pointwise displacement reference is added.

    Intended for serial execution.
    """

    # ------------------------------------------------------------
    # Validation
    # ------------------------------------------------------------

    if mesh.geometry().dim() != 3:
        raise ValueError("A 3D mesh is required.")

    if MPI.size(mesh.mpi_comm()) != 1:
        raise ValueError(
            "This implementation is intended for serial execution."
        )

    if min(length, width, shear_modulus, boundary_tolerance) <= 0:
        raise ValueError(
            "Dimensions, shear modulus, and tolerance must be positive."
        )

    if front_boundary_condition not in (
        "water_pressure", "displacement"
    ):
        raise ValueError(
            "front_boundary_condition must be "
            "'water_pressure' or 'displacement'."
        )

    if lateral_boundary_condition not in (
        "fixed", "free_slip", "ocean_pressure"
    ):
        raise ValueError(
            "lateral_boundary_condition must be "
            "'fixed', 'free_slip', or 'ocean_pressure'."
        )

    if (
        front_boundary_condition == "displacement"
        and front_displacement is None
    ):
        raise ValueError(
            "front_displacement is required for displacement loading."
        )

    coordinates = mesh.coordinates()
    half_width = width / 2.0

    if (
        np.min(coordinates[:, 1]) < -boundary_tolerance
        or np.max(coordinates[:, 1])
        > half_width + boundary_tolerance
    ):
        raise ValueError(
            "The symmetry solver requires 0 <= y <= width/2."
        )

    # ------------------------------------------------------------
    # Function space
    # ------------------------------------------------------------

    print("Creating mixed function space...", flush=True)

    pressure_element = FiniteElement(
        "CG", mesh.ufl_cell(), 1
    )
    displacement_element = VectorElement(
        "CG", mesh.ufl_cell(), 2
    )

    mixed_space = FunctionSpace(
        mesh,
        MixedElement([
            pressure_element,
            displacement_element,
        ]),
    )

    print(
        "Mixed degrees of freedom:",
        mixed_space.dim(),
        flush=True,
    )

    pressure, displacement = TrialFunctions(mixed_space)
    pressure_test, displacement_test = TestFunctions(mixed_space)

    def strain_tensor(field):
        return sym(grad(field))

    # ------------------------------------------------------------
    # Boundary definitions and markers
    # ------------------------------------------------------------

    boundary_ids = {
        "submerged_surface": 1,
        "upper_surface": 2,
        "upstream": 3,
        "calving_front": 4,
        "centerline": 5,
        "outer_margin": 6,
    }

    class UpstreamBoundary(SubDomain):
        def inside(self, position, on_boundary):
            return on_boundary and near(
                position[0], 0.0, boundary_tolerance
            )

    class CalvingFront(SubDomain):
        def inside(self, position, on_boundary):
            return on_boundary and near(
                position[0], length, boundary_tolerance
            )

    class CenterlineBoundary(SubDomain):
        def inside(self, position, on_boundary):
            return on_boundary and near(
                position[1], 0.0, boundary_tolerance
            )

    class OuterMargin(SubDomain):
        def inside(self, position, on_boundary):
            return on_boundary and near(
                position[1], half_width, boundary_tolerance
            )

    upstream_boundary = UpstreamBoundary()
    calving_front_boundary = CalvingFront()
    centerline_boundary = CenterlineBoundary()
    outer_margin_boundary = OuterMargin()

    boundaries = MeshFunction(
        "size_t", mesh, mesh.topology().dim() - 1
    )
    boundaries.set_all(0)

    mesh.init(2, 3)
    mesh.init(2, 0)

    for boundary_facet in facets(mesh):
        if not boundary_facet.exterior():
            continue

        facet_coordinates = coordinates[
            boundary_facet.entities(0)
        ]

        if np.all(
            np.abs(facet_coordinates[:, 0])
            <= boundary_tolerance
        ):
            marker = boundary_ids["upstream"]

        elif np.all(
            np.abs(facet_coordinates[:, 0] - length)
            <= boundary_tolerance
        ):
            marker = boundary_ids["calving_front"]

        elif np.all(
            np.abs(facet_coordinates[:, 1])
            <= boundary_tolerance
        ):
            marker = boundary_ids["centerline"]

        elif np.all(
            np.abs(facet_coordinates[:, 1] - half_width)
            <= boundary_tolerance
        ):
            marker = boundary_ids["outer_margin"]

        elif np.mean(facet_coordinates[:, 2]) <= sea_level:
            marker = boundary_ids["submerged_surface"]

        else:
            marker = boundary_ids["upper_surface"]

        boundaries[boundary_facet] = marker

    surface_measure = Measure(
        "ds", domain=mesh, subdomain_data=boundaries
    )
    volume_measure = Measure("dx", domain=mesh)

    #print("Marked half-domain boundary areas (m^2):", flush=True)

    #for name, marker in boundary_ids.items():
    #    area = assemble(
    #        Constant(1.0) * surface_measure(marker)
    #    )
    #    print(
    #        "  {}: {:.6g}".format(name, area),
    #        flush=True,
    #    )
    #
    #    if name in (
    #        "upstream", "calving_front", "centerline", "outer_margin"
    #    ) and area <= 0.0:
    #        raise RuntimeError(
    #            "Missing marked boundary: " + name
    #        )

    # ------------------------------------------------------------
    # Essential boundary conditions
    # ------------------------------------------------------------

    class ParabolicInflowDisplacement(UserExpression):

        def __init__(self, center_displacement, shelf_width, **kwargs):
            super().__init__(**kwargs)
            self.center_displacement = float(center_displacement)
            self.shelf_width = float(shelf_width)

        def eval(self, values, position):
            normalized_y = 2.0 * position[1] / self.shelf_width

            values[0] = (
                self.center_displacement
                * (1.0 - normalized_y * normalized_y)
            )

        def value_shape(self):
            return ()


    upstream_displacement_profile = ParabolicInflowDisplacement(
        center_displacement=back_displacement,
        shelf_width=width,
        degree=2,
    )

    boundary_conditions = [
        # Prescribe ONLY along-flow displacement at the upstream face.
        DirichletBC(
            mixed_space.sub(1).sub(0),
            upstream_displacement_profile,
            upstream_boundary,
        ),

        # Retain centerline symmetry: u_y = 0.
        DirichletBC(
            mixed_space.sub(1).sub(1),
            Constant(0.0),
            centerline_boundary,
        ),
]

    if lateral_boundary_condition == "fixed":
        boundary_conditions.append(
            DirichletBC(
                mixed_space.sub(1),
                Constant((back_displacement, 0.0, 0.0)),
                outer_margin_boundary,
            )
        )

    elif lateral_boundary_condition == "free_slip":
        boundary_conditions.append(
            DirichletBC(
                mixed_space.sub(1).sub(1),
                Constant(0.0),
                outer_margin_boundary,
            )
        )

    # Ocean-pressure outer margin: no displacement constraint.
    # Centerline symmetry already removes cross-flow translation.

    if front_boundary_condition == "displacement":
        # Fixed outer margin takes precedence at shared DOFs.
        boundary_conditions.insert(
            0,
            DirichletBC(
                mixed_space.sub(1).sub(0),
                Constant(float(front_displacement)),
                calving_front_boundary,
            ),
        )

    # ------------------------------------------------------------
    # Loads and restoring terms
    # ------------------------------------------------------------

    normal = FacetNormal(mesh)
    vertical_direction = Constant((0.0, 0.0, 1.0))

    body_force = Constant(
        (0.0, 0.0, -ice_density * gravity)
    )

    water_pressure = Expression(
        "rho_g * (sea_level - x[2]) * (x[2] < sea_level)",
        rho_g=seawater_density * gravity,
        sea_level=sea_level,
        degree=2,
    )

    vertical_displacement = dot(
        displacement, vertical_direction
    )
    vertical_test = dot(
        displacement_test, vertical_direction
    )

    lower_restoring_coefficient = (
        -(seawater_density - ice_density)
        * gravity
        * normal[2]
    )

    upper_restoring_coefficient = (
        ice_density * gravity * normal[2]
    )

    ocean_pressure_boundary_ids = [
        boundary_ids["submerged_surface"],
    ]

    if front_boundary_condition == "water_pressure":
        ocean_pressure_boundary_ids.append(
            boundary_ids["calving_front"]
        )

    if lateral_boundary_condition == "ocean_pressure":
        ocean_pressure_boundary_ids.append(
            boundary_ids["outer_margin"]
        )

    # The centerline is NOT a pressure-loaded boundary.

    # ------------------------------------------------------------
    # Weak form
    # ------------------------------------------------------------

    weak_form = (
        inner(
            2.0 * shear_modulus * strain_tensor(displacement),
            strain_tensor(displacement_test),
        ) * volume_measure

        - pressure
        * div(displacement_test)
        * volume_measure

        + pressure_test
        * div(displacement)
        * volume_measure

        - inner(body_force, displacement_test)
        * volume_measure

        + lower_restoring_coefficient
        * vertical_displacement
        * vertical_test
        * surface_measure(boundary_ids["submerged_surface"])

        + upper_restoring_coefficient
        * vertical_displacement
        * vertical_test
        * surface_measure(boundary_ids["upper_surface"])
    )

    for marker in ocean_pressure_boundary_ids:
        weak_form += (
            inner(
                water_pressure * normal,
                displacement_test,
            ) * surface_measure(marker)
        )

    # ------------------------------------------------------------
    # Solve
    # ------------------------------------------------------------

    solution = Function(mixed_space)

    problem = LinearVariationalProblem(
        lhs(weak_form),
        rhs(weak_form),
        solution,
        boundary_conditions,
    )

    solver = LinearVariationalSolver(problem)
    solver.parameters["linear_solver"] = "mumps"

    print("Starting assembly and linear solve...", flush=True)
    solver.solve()
    print("Linear solve complete.", flush=True)

    pressure_solution, displacement_solution = solution.split(
        deepcopy=True
    )

    displacement_solution.rename(
        "displacement", "Elastic displacement"
    )

    # ------------------------------------------------------------
    # Stress output
    # ------------------------------------------------------------

    elastic_strain = strain_tensor(displacement_solution)

    total_stress_expression = (
        2.0 * shear_modulus * elastic_strain
        - pressure_solution * Identity(3)
    )

    effective_stress_expression = (
        total_stress_expression
        + water_pressure * Identity(3)
    )

    scalar_output_space = FunctionSpace(mesh, "DG", 1)
    tensor_output_space = TensorFunctionSpace(mesh, "DG", 1)

    print("Computing stress output fields...", flush=True)
    print("")

    #pressure_output = project(
    #    pressure_solution, scalar_output_space
    #)
    #pressure_output.rename("pressure", "Elastic pressure")

    #total_stress = project(
    #    total_stress_expression, tensor_output_space
    #)
    #total_stress.rename("total_stress", "Total stress")

    #effective_stress = project(
    #    effective_stress_expression, tensor_output_space
    #)
    #effective_stress.rename(
    #    "effective_stress", "Effective stress"
    #)

    #total_stress = project_locally(
    #    total_stress_expression, tensor_output_space)

    effective_stress = project_locally(
        effective_stress_expression, tensor_output_space)

    results = {
        #"pressure": pressure_output,
        "displacement": displacement_solution,
        #"total_stress": total_stress,
        "effective_stress": effective_stress,
        "boundaries": boundaries,
        "boundary_ids": boundary_ids,
        "full_domain_energy_multiplier": 2.0,
    }

    component_indices = {
        "xx": (0, 0),
        "yy": (1, 1),
        "zz": (2, 2),
        "xy": (0, 1),
        "xz": (0, 2),
        "yz": (1, 2),
    }

    for component_name, indices in component_indices.items():
        row, column = indices

        total_component = project(
            total_stress_expression[row, column],
            scalar_output_space,
        )
        total_component.rename(
            "stress_" + component_name,
            "Total stress " + component_name,
        )

        effective_component = project(
            effective_stress_expression[row, column],
            scalar_output_space,
        )
        effective_component.rename(
            "effective_stress_" + component_name,
            "Effective stress " + component_name,
        )

        results["stress_" + component_name] = total_component

        results[
            "effective_stress_" + component_name
        ] = effective_component

    # ------------------------------------------------------------
    # Half-domain energy integrals
    # ------------------------------------------------------------

    #solved_vertical_displacement = dot(
    #    displacement_solution, vertical_direction
    #)

    #elastic_energy = assemble(
    #    shear_modulus
    #    * inner(elastic_strain, elastic_strain)
    #    * volume_measure
    #)

    #restoring_energy = assemble(
    #    0.5
    #    * lower_restoring_coefficient
    #    * solved_vertical_displacement**2
    #    * surface_measure(boundary_ids["submerged_surface"])
    #
    #    + 0.5
    #    * upper_restoring_coefficient
    #    * solved_vertical_displacement**2
    #    * surface_measure(boundary_ids["upper_surface"])
    #)

    #body_force_work = assemble(
    #    inner(body_force, displacement_solution)
    #    * volume_measure
    #)

    #pressure_potential = 0.0

    #for marker in ocean_pressure_boundary_ids:
    #    pressure_potential += assemble(
    #        inner(
    #            water_pressure * normal,
    #            displacement_solution,
    #        ) * surface_measure(marker)
    #    )

    #results.update({
    #    "elastic_energy": elastic_energy,
    #    "restoring_energy": restoring_energy,
    #    "body_force_work": body_force_work,
    #    "pressure_potential": pressure_potential,
    #    "potential_energy": (
    #        elastic_energy
    #        + restoring_energy
    #        - body_force_work
    #        + pressure_potential
    #    ),
    #})

    return results