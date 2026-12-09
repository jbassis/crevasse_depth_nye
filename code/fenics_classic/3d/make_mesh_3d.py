import numpy as np
import gmsh
import meshio

from dolfin import Mesh, XDMFFile


def create_ice_shelf_mesh(
    length,
    width,
    ice_thickness,
    crevasse_spacing,
    crevasse_depth,
    mesh_size,
    crevasse_width_fraction=1.0,
    crevasse_opening=1.0,
    crevasse_mesh_size=None,
    bottom_elevation=None,
    first_crevasse_offset=None,
    output_prefix="ice_shelf_crevasses_half_domain",
):
    """
    Create the positive-y half of a centerline-symmetric ice shelf.

    Coordinates
    -----------
    x: 0 to length
    y: 0 to width/2
    z: bottom_elevation to bottom_elevation + ice_thickness

    width:
        FULL physical shelf width.

    crevasse_width_fraction:
        Fraction of the FULL shelf width occupied by each centered
        crevasse. In the half-domain, each crevasse extends from
        y = 0 to y = crevasse_width_fraction * width/2.

    crevasse_depth:
        Penetration upward from the bottom, in meters.

    crevasse_opening:
        Total along-flow opening at the bottom, in meters.

    Returns a tetrahedral mesh for FEniCS Classic.
    """

    if min(length, width, ice_thickness, crevasse_spacing, mesh_size) <= 0:
        raise ValueError(
            "Dimensions, crevasse spacing, and mesh size must be positive."
        )

    if not 0.0 <= crevasse_depth < ice_thickness:
        raise ValueError(
            "crevasse_depth must lie between 0 and ice_thickness."
        )

    if crevasse_depth == 0.0:

        if bottom_elevation is None:
            bottom_elevation = (
                -(910.0 / 1020.0) * ice_thickness
            )

        gmsh_filename = output_prefix + ".msh"
        xdmf_filename = output_prefix + ".xdmf"

        gmsh.initialize()
        gmsh.option.setNumber("General.Terminal", 0)

        try:
            gmsh.model.add("uncrevassed_ice_shelf_half_domain")

            shelf_volume = gmsh.model.occ.addBox(
                0.0,
                0.0,
                bottom_elevation,
                length,
                width / 2.0,
                ice_thickness,
            )

            gmsh.model.occ.synchronize()

            ice_group = gmsh.model.addPhysicalGroup(
                3, [shelf_volume]
            )
            gmsh.model.setPhysicalName(3, ice_group, "ice")

            gmsh.model.mesh.setSize(
                gmsh.model.getEntities(0),
                mesh_size,
            )

            gmsh.option.setNumber("Mesh.MeshSizeMin", mesh_size)
            gmsh.option.setNumber("Mesh.MeshSizeMax", mesh_size)
            gmsh.option.setNumber("Mesh.ElementOrder", 1)

            gmsh.model.mesh.generate(3)
            gmsh.write(gmsh_filename)

        finally:
            gmsh.finalize()

        gmsh_mesh = meshio.read(gmsh_filename)

        if "tetra" not in gmsh_mesh.cells_dict:
            raise RuntimeError(
                "The uncrevassed mesh contains no tetrahedra."
            )

        meshio.write(
            xdmf_filename,
            meshio.Mesh(
                points=gmsh_mesh.points,
                cells={"tetra": gmsh_mesh.cells_dict["tetra"]},
            ),
        )

        mesh = Mesh()

        with XDMFFile(xdmf_filename) as mesh_file:
            mesh_file.read(mesh)

        return mesh

    if not 0.0 < crevasse_width_fraction <= 1.0:
        raise ValueError(
            "crevasse_width_fraction must lie in (0, 1]."
        )

    if not 0.0 < crevasse_opening < crevasse_spacing:
        raise ValueError(
            "crevasse_opening must lie between 0 and crevasse_spacing."
        )

    if crevasse_mesh_size is None:
        crevasse_mesh_size = mesh_size / 4.0

    if crevasse_mesh_size <= 0:
        raise ValueError("crevasse_mesh_size must be positive.")

    if bottom_elevation is None:
        bottom_elevation = -(910.0 / 1020.0) * ice_thickness

    if first_crevasse_offset is None:
        first_crevasse_offset = crevasse_spacing / 2.0

    if not 0.0 <= first_crevasse_offset < crevasse_spacing:
        raise ValueError(
            "first_crevasse_offset must lie in [0, crevasse_spacing)."
        )

    half_width = width / 2.0
    half_crevasse_width = crevasse_width_fraction * half_width
    half_crevasse_opening = crevasse_opening / 2.0

    crevasse_tip_elevation = bottom_elevation + crevasse_depth

    crevasse_centers = np.arange(
        first_crevasse_offset, length, crevasse_spacing
    )

    crevasse_centers = crevasse_centers[
        (crevasse_centers > half_crevasse_opening)
        & (crevasse_centers < length - half_crevasse_opening)
    ]

    if len(crevasse_centers) == 0:
        raise ValueError("No complete crevasses fit inside the domain.")

    gmsh_filename = output_prefix + ".msh"
    xdmf_filename = output_prefix + ".xdmf"

    gmsh.initialize()
    gmsh.option.setNumber("General.Terminal", 0)
    

    try:
        gmsh.model.add("ice_shelf_centerline_symmetry")
        geometry = gmsh.model.occ

        shelf_volume = geometry.addBox(
            0.0,
            0.0,
            bottom_elevation,
            length,
            half_width,
            ice_thickness,
        )

        geometry_padding = (
            1.0e-5 * max(length, width, ice_thickness)
        )

        # Extend cutters beyond the symmetry plane so the cut
        # unambiguously opens the crevasse at y = 0.
        crevasse_start_y = -geometry_padding

        if crevasse_width_fraction == 1.0:
            crevasse_end_y = half_width + geometry_padding
        else:
            crevasse_end_y = half_crevasse_width

        crevasse_extrusion_width = (
            crevasse_end_y - crevasse_start_y
        )

        crevasse_cutting_volumes = []

        for crevasse_center_x in crevasse_centers:
            left_bottom_point = geometry.addPoint(
                crevasse_center_x - half_crevasse_opening,
                crevasse_start_y,
                bottom_elevation,
            )

            right_bottom_point = geometry.addPoint(
                crevasse_center_x + half_crevasse_opening,
                crevasse_start_y,
                bottom_elevation,
            )

            tip_point = geometry.addPoint(
                crevasse_center_x,
                crevasse_start_y,
                crevasse_tip_elevation,
            )

            bottom_edge = geometry.addLine(
                left_bottom_point, right_bottom_point
            )
            right_wall_edge = geometry.addLine(
                right_bottom_point, tip_point
            )
            left_wall_edge = geometry.addLine(
                tip_point, left_bottom_point
            )

            crevasse_outline = geometry.addCurveLoop([
                bottom_edge,
                right_wall_edge,
                left_wall_edge,
            ])

            crevasse_cross_section = geometry.addPlaneSurface(
                [crevasse_outline]
            )

            extruded_entities = geometry.extrude(
                [(2, crevasse_cross_section)],
                0.0,
                crevasse_extrusion_width,
                0.0,
            )

            crevasse_cutting_volumes.extend(
                entity
                for entity in extruded_entities
                if entity[0] == 3
            )

        ice_entities, _ = geometry.cut(
            [(3, shelf_volume)],
            crevasse_cutting_volumes,
            removeObject=True,
            removeTool=True,
        )

        geometry.synchronize()

        ice_volume_tags = [
            tag for dimension, tag in ice_entities
            if dimension == 3
        ]

        if not ice_volume_tags:
            raise RuntimeError(
                "The Boolean cut did not produce an ice volume."
            )

        ice_group = gmsh.model.addPhysicalGroup(
            3, ice_volume_tags
        )
        gmsh.model.setPhysicalName(3, ice_group, "ice")

        gmsh.model.mesh.setSize(
            gmsh.model.getEntities(0), mesh_size
        )

        crevasse_front_edges = []
        geometry_tolerance = (
            1.0e-6 * max(length, width, ice_thickness)
        )

        for dimension, edge_tag in gmsh.model.getEntities(1):
            x_min, y_min, z_min, x_max, y_max, z_max = (
                gmsh.model.getBoundingBox(dimension, edge_tag)
            )

            at_tip_elevation = (
                abs(z_min - crevasse_tip_elevation)
                < geometry_tolerance
                and abs(z_max - crevasse_tip_elevation)
                < geometry_tolerance
            )

            extends_across_flow = (
                abs(x_max - x_min) < geometry_tolerance
                and y_max - y_min > geometry_tolerance
            )

            if at_tip_elevation and extends_across_flow:
                crevasse_front_edges.append(edge_tag)

        if not crevasse_front_edges:
            raise RuntimeError(
                "Could not identify the crevasse-front edges."
            )

        distance_field = gmsh.model.mesh.field.add("Distance")
        gmsh.model.mesh.field.setNumbers(
            distance_field, "CurvesList", crevasse_front_edges
        )
        gmsh.model.mesh.field.setNumber(
            distance_field, "Sampling", 200
        )

        refinement_field = gmsh.model.mesh.field.add("Threshold")

        refinement_settings = {
            "InField": distance_field,
            "SizeMin": crevasse_mesh_size,
            "SizeMax": mesh_size,
            "DistMin": 2.0 * crevasse_mesh_size,
            "DistMax": 3.0 * mesh_size,
        }

        for setting, value in refinement_settings.items():
            gmsh.model.mesh.field.setNumber(
                refinement_field, setting, value
            )

        gmsh.model.mesh.field.setAsBackgroundMesh(
            refinement_field
        )

        gmsh.option.setNumber(
            "Mesh.MeshSizeMin", crevasse_mesh_size
        )
        gmsh.option.setNumber("Mesh.MeshSizeMax", mesh_size)
        gmsh.option.setNumber(
            "Mesh.MeshSizeExtendFromBoundary", 0
        )
        gmsh.option.setNumber("Mesh.ElementOrder", 1)

        gmsh.model.mesh.generate(3)
        gmsh.write(gmsh_filename)

    finally:
        gmsh.finalize()

    gmsh_mesh = meshio.read(gmsh_filename)

    if "tetra" not in gmsh_mesh.cells_dict:
        raise RuntimeError("The Gmsh output contains no tetrahedra.")

    meshio.write(
        xdmf_filename,
        meshio.Mesh(
            points=gmsh_mesh.points,
            cells={"tetra": gmsh_mesh.cells_dict["tetra"]},
        ),
    )

    mesh = Mesh()

    with XDMFFile(xdmf_filename) as mesh_file:
        mesh_file.read(mesh)

    return mesh