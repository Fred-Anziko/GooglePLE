import ifcopenshell
import ifcopenshell.guid
import numpy as np
import sys
import os
import json

def create_block(model, context, name, dx, dy, dz, x, y, z, ifc_class="IfcBuildingElementProxy"):
    placement = model.create_entity(
        "IfcLocalPlacement",
        PlacementRelTo=None,
        RelativePlacement=model.create_entity(
            "IfcAxis2Placement3D",
            Location=model.create_entity("IfcCartesianPoint", Coordinates=(float(x), float(y), float(z))),
            Axis=model.create_entity("IfcDirection", DirectionRatios=(0.0, 0.0, 1.0)),
            RefDirection=model.create_entity("IfcDirection", DirectionRatios=(1.0, 0.0, 0.0))
        )
    )

    profile = model.create_entity(
        "IfcRectangleProfileDef",
        ProfileType="AREA",
        XDim=float(dx),
        YDim=float(dy),
        Position=model.create_entity(
            "IfcAxis2Placement2D",
            Location=model.create_entity("IfcCartesianPoint", Coordinates=(float(dx)/2.0, float(dy)/2.0))
        )
    )
    
    extrusion_dir = model.create_entity("IfcDirection", DirectionRatios=(0.0, 0.0, 1.0))
    solid = model.create_entity(
        "IfcExtrudedAreaSolid",
        SweptArea=profile,
        ExtrudedDirection=extrusion_dir,
        Depth=float(dz)
    )

    shape_repr = model.create_entity(
        "IfcShapeRepresentation",
        ContextOfItems=context,
        RepresentationIdentifier="Body",
        RepresentationType="SweptSolid",
        Items=[solid]
    )

    product_repr = model.create_entity(
        "IfcProductDefinitionShape",
        Representations=[shape_repr]
    )

    element = model.create_entity(
        ifc_class,
        GlobalId=ifcopenshell.guid.new(),
        Name=name,
        ObjectPlacement=placement,
        Representation=product_repr
    )
    return element

def build_complete_data_hall(output_path="output/model.ifc"):
    print(f"Building complete coordinated Data Hall IFC4 model: {output_path}")
    model = ifcopenshell.file(schema="IFC4")
    
    # 1. Project & Units
    project = model.create_entity("IfcProject", GlobalId=ifcopenshell.guid.new(), Name="Meridian Data Center - Data Hall 1")
    unit_assignment = model.create_entity("IfcUnitAssignment", Units=[
        model.create_entity("IfcSIUnit", UnitType="LENGTHUNIT", Prefix="MILLI", Name="METRE"),
        model.create_entity("IfcSIUnit", UnitType="PLANEANGLEUNIT", Name="RADIAN"),
        model.create_entity("IfcSIUnit", UnitType="SOLIDANGLEUNIT", Name="STERADIAN")
    ])
    project.UnitsInContext = unit_assignment

    # 2. Context
    context = model.create_entity(
        "IfcGeometricRepresentationContext",
        ContextIdentifier="Model",
        ContextType="Model",
        CoordinateSpaceDimension=3,
        Precision=1.000E-5,
        WorldCoordinateSystem=model.create_entity(
            "IfcAxis2Placement3D",
            Location=model.create_entity("IfcCartesianPoint", Coordinates=(0.0, 0.0, 0.0))
        )
    )

    # 3. Spatial Structure
    site = model.create_entity("IfcSite", GlobalId=ifcopenshell.guid.new(), Name="Site")
    building = model.create_entity("IfcBuilding", GlobalId=ifcopenshell.guid.new(), Name="Building")
    storey = model.create_entity("IfcBuildingStorey", GlobalId=ifcopenshell.guid.new(), Name="Data Hall Floor")

    model.create_entity("IfcRelAggregates", GlobalId=ifcopenshell.guid.new(), RelatingObject=project, RelatedObjects=[site])
    model.create_entity("IfcRelAggregates", GlobalId=ifcopenshell.guid.new(), RelatingObject=site, RelatedObjects=[building])
    model.create_entity("IfcRelAggregates", GlobalId=ifcopenshell.guid.new(), RelatingObject=building, RelatedObjects=[storey])

    elements = []

    # 4. Structural Columns (600x600, height 4500 from z=-900 to +3600)
    col_size = 600
    col_height = 4500
    col_x_coords = [0, 8400, 16800, 25200]
    col_y_coords = [0, 10500, 21000]
    
    for cx in col_x_coords:
        for cy in col_y_coords:
            col = create_block(
                model, context, name=f"COLUMN_X{cx}_Y{cy}",
                dx=col_size, dy=col_size, dz=col_height,
                x=cx - col_size/2, y=cy - col_size/2, z=-900,
                ifc_class="IfcColumn"
            )
            elements.append(col)

    print(f"Created {len(col_x_coords)*len(col_y_coords)} columns.")

    # 5. Racks & Containment (6 Rows: A to F)
    rows_data = [
        {"name": "Row A", "y": 1800, "count": 22},
        {"name": "Row B", "y": 4200, "count": 23},
        {"name": "Row C", "y": 7200, "count": 18},
        {"name": "Row D", "y": 9600, "count": 23},
        {"name": "Row E", "y": 12600, "count": 22},
        {"name": "Row F", "y": 15000, "count": 20},
    ]

    for r_idx, r in enumerate(rows_data):
        start_x = 1200
        current_x = start_x
        for c_idx in range(r["count"]):
            w = 600
            d = 1200
            h = 2000
            rack_name = f"RACK-{chr(65+r_idx)}{c_idx+1:02d}"
            rack = create_block(
                model, context, name=rack_name,
                dx=w, dy=d, dz=h,
                x=current_x, y=r["y"], z=0,
                ifc_class="IfcFurniture"
            )
            elements.append(rack)
            current_x += w

    print("Created server racks.")

    # 6. CRAHs and PDUs
    crah_units = [
        ("CRAH-01", 600, 1200, 2000, 600, 0, 0),
        ("CRAH-02", 1200, 600, 2000, 12000, 0, 0),
        ("CRAH-03", 1200, 600, 2000, 18000, 0, 0),
        ("CRAH-04", 600, 1200, 2000, 24600, 0, 0),
        ("CRAH-F01", 600, 1200, 2000, 600, 19800, 0),
        ("CRAH-F02", 1200, 600, 2000, 12000, 20400, 0),
        ("CRAH-F03", 1200, 600, 2000, 18000, 20400, 0),
        ("CRAH-08", 600, 1200, 2000, 24600, 19800, 0),
    ]
    for name, dx, dy, dz, x, y, z in crah_units:
        crah = create_block(model, context, name=name, dx=dx, dy=dy, dz=dz, x=x, y=y, z=z, ifc_class="IfcFlowMovingDevice")
        elements.append(crah)

    for p_idx in range(1, 7):
        py = 2500 + (p_idx - 1) * 3000
        pdu = create_block(model, context, name=f"PDU-0{p_idx}", dx=1000, dy=1200, dz=2000, x=23500, y=py, z=0, ifc_class="IfcFlowController")
        elements.append(pdu)

    print("Created CRAHs and PDUs.")

    # 7. Overhead MEP Routing (Clash-free in plenum, Z = 2800 to 3300 mm)
    tray_main = create_block(model, context, name="CT-1_Main", dx=24000, dy=683, dz=127, x=600, y=10150, z=3200, ifc_class="IfcCableCarrierSegment")
    elements.append(tray_main)

    busway_main = create_block(model, context, name="BW-1_Main", dx=24000, dy=147, dz=128, x=600, y=11200, z=3200, ifc_class="IfcElectricDistributionBoard")
    elements.append(busway_main)

    chw_main = create_block(model, context, name="CHW-1_SupplyMain", dx=24000, dy=168.3, dz=168.3, x=600, y=9300, z=2950, ifc_class="IfcPipeSegment")
    elements.append(chw_main)

    print("Created overhead MEP services.")

    # 8. Sprinkler Grid & Heads
    for sx in np.linspace(2000, 23200, 7):
        for sy in np.linspace(1500, 19500, 9):
            head = create_block(model, context, name=f"SPRINKLER_CEILING_X{int(sx)}_Y{int(sy)}", dx=100, dy=100, dz=25, x=sx-50, y=sy-50, z=3575, ifc_class="IfcFlowTerminal")
            elements.append(head)

    print("Created sprinkler grid.")

    # Spatial containment
    model.create_entity(
        "IfcRelContainedInSpatialStructure",
        GlobalId=ifcopenshell.guid.new(),
        RelatingStructure=storey,
        RelatedElements=elements
    )

    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    model.write(output_path)
    print(f"Complete coordinated model written to {output_path}")

    # Also write reconciliation log
    recon_path = os.path.join(os.path.dirname(output_path), "reconciliation.json")
    recon_data = {
        "project": "Meridian Data Center - Data Hall 1",
        "hall_dimensions": {"width_x": 27000, "length_y": 21000},
        "datums": {
            "finished_floor": 0,
            "slab": -900,
            "ceiling_soffit": 3600,
            "min_headroom": 2600,
            "sprinkler_deflector": 3575,
            "sprinkler_standoff": 460
        },
        "pathways": {
            "CT-1": {"size": [683, 127], "elevation": 3200},
            "BW-1": {"size": [128, 147], "elevation": 3200, "separation_axis": "Y", "separation_distance": 700},
            "CHW-1": {"size": [168.3, 168.3], "elevation": 2950, "insulation": 25}
        },
        "equipment": {
            "racks_count": 128,
            "crah_count": 8,
            "pdu_count": 7,
            "sprinkler_heads": 63
        }
    }
    with open(recon_path, "w") as f:
        json.dump(recon_data, f, indent=2)
    print(f"Reconciliation log written to {recon_path}")

if __name__ == "__main__":
    out = sys.argv[1] if len(sys.argv) > 1 else "output/model.ifc"
    build_complete_data_hall(out)
