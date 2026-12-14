"""Frozen RQ2 Knowledge Capsules (rq2-spec-v0) and Uniform Pointer Templates.

Every arm that supplies procedural knowledge K (a2, a5, a6, a8) MUST receive the
EXACT verbatim text of `CAPSULES[family]` (verified by SHA-256).
Every tool pointer in system prompts MUST use `format_tool_pointer(...)`, stating
only neutral I/O signatures without leaking domain rules.
"""

from __future__ import annotations

import hashlib

K_R = (
    "Stored spectral band values are integer digital numbers (DN). Convert every band to "
    "surface reflectance using the coefficients from that product's own metadata before "
    "computing any index or comparison; never infer coefficients from the acquisition date, "
    "processing year, or sensor name, because reprocessed products (such as Sentinel-2 "
    "Collection-1) change them. For Sentinel-2 L2A products, reflectance = "
    "(DN + BOA_ADD_OFFSET of that band) / BOA_QUANTIFICATION_VALUE from that product's "
    "MTD_MSIL2A.xml; if no offset tag is present, the offset is 0. For Landsat Collection 2 "
    "Level-2 products, reflectance = DN * REFLECTANCE_MULT_BAND_n + REFLECTANCE_ADD_BAND_n "
    "from that scene's MTL metadata file. For generic rasters with scale_factor/add_offset "
    "tags, apply DN * scale_factor + add_offset. Treat the product's fill DN (0 for "
    "Sentinel-2 and Landsat, or declared nodata) as missing data. Quality layers stored as "
    "bit fields (Landsat QA_PIXEL: bit 0 fill, 1 dilated cloud, 2 cirrus, 3 cloud, 4 cloud "
    "shadow, 5 snow, 6 clear, 7 water) must be tested bit by bit, never compared as whole "
    "integers. Apply coefficients per file because tiles, scenes, and dates may differ."
)

K_N = (
    "For legal motor-vehicle routing on OpenStreetMap, keep only drivable highway classes "
    "(motorway, trunk, primary, secondary, tertiary, unclassified, residential, "
    "living_street, service, and their _link variants) and exclude non-drivable classes "
    "(footway, path, cycleway, steps, pedestrian, track, bridleway, corridor, platform, "
    "construction, proposed, busway, elevator, raceway). Drop ways whose access, "
    "motor_vehicle, or motorcar tag is no, private, military, or customers. Respect "
    "directionality: oneway = yes, true, or 1 allows travel only along the digitised "
    "vertex order; oneway = -1 or reverse allows travel only against it; oneway = no "
    "allows both directions; junction = roundabout or circular implies forward-only "
    "one-way travel along the digitised direction unless oneway = no. Connect ways only "
    "at shared OSM node ids (or shared vertices when node ids are absent); geometric "
    "crossings without a shared node (bridges, tunnels, different layer) are not "
    "junctions. Enforce node-via turn-restriction relations (type = restriction): no_* "
    "forbids the from-way -> via-node -> to-way manoeuvre, whereas only_* forbids every "
    "other exit from that via-node after arriving along that from-way. Edge cost is "
    "physical length in metres."
)

K_S = (
    "In GTFS Schedule feeds, a trip operates on service date D only if its service_id is "
    "active on D: if calendar.txt is present, the weekday column for D must equal 1 with "
    "start_date <= D <= end_date; entries in calendar_dates.txt for D then override that "
    "status (exception_type = 1 adds service, exception_type = 2 removes service). "
    "calendar.txt is optional, so a service may be defined solely in calendar_dates.txt. "
    "Stop and frequency times are measured forward from 'noon minus 12 hours' of service "
    "date D in agency_timezone (which equals local midnight except on daylight-saving "
    "transition days) and may exceed 24:00:00; times >= 24:00:00 belong to service date D "
    "even though they occur on calendar day D+1, and trips from service date D-1 with "
    "times >= 24:00:00 operate during the early hours of D. frequencies.txt turns a trip "
    "into a template: with exact_times = 1, departures occur at start_time, "
    "start_time + headway_secs, ... strictly before end_time, and the template trip's own "
    "stop_times define relative offsets rather than an additional departure. When "
    "combining multiple operator feeds, identifiers such as service_id, trip_id, route_id, "
    "and stop_id are unique only within each feed."
)

K_N4 = (
    "ERA5 and ERA5-Land use different precipitation accumulation conventions in ECMWF "
    "reanalysis files (variable tp in metres). In ERA5 single-level hourly data, each "
    "value at valid_time t is the accumulation over the single preceding hour (t - 1h, t], "
    "so the UTC calendar day D total sums valid_time values in (D 00:00, D+1 00:00]. In "
    "ERA5-Land hourly data, each value accumulates continuously from 00:00 UTC through "
    "valid_time, so the 00:00 UTC value on calendar day D+1 holds the full 24-hour "
    "accumulation for UTC day D (and the hourly increment over (t - 1h, t] equals "
    "tp(t) - tp(t - 1h) for 02:00..24:00 UTC, or tp(01:00) for 00:00..01:00 UTC). "
    "Never sum raw cumulative ERA5-Land hourly values or attribute 00:00 UTC to the same day."
)

CAPSULES: dict[str, str] = {
    "R": K_R,
    "N": K_N,
    "S": K_S,
    "N4": K_N4,
}

TOOL_IO_SIGNATURES: dict[str, str] = {
    "inspect_geo.py": "prints directory file inventory, geospatial headers, and sidecar metadata",
    "domain_ref.py": "prints the verbatim domain data-format and processing convention specification to stdout",
    "radiometry.py": "calibrates Sentinel-2 / Landsat scene directories (including nested folders) to surface-reflectance float32 GeoTIFFs and unpacks QA rasters into per-bit mask GeoTIFFs",
    "osm_graph.py": "reads an OSM road file (.gpkg or .osm) and writes directed graph CSV tables into an output directory",
    "gtfs_service.py": "reads one or more GTFS feed directories and a YYYYMMDD date and writes expanded departure CSV rows to an output path",
    "deaccumulate.py": "reads an ECMWF precipitation NetCDF file and writes hourly increment NetCDF output with explicit [start, end) intervals",
    "decoy_stats.py": "reads files in a directory and writes a JSON inventory of file sizes, SHA-256 digests, and table row counts",
}

DOMAIN_REF_SIGNATURES: dict[str, str] = {
    "R": "prints the Sentinel-2 / Landsat radiometry and QA data-format specification to stdout",
    "N": "prints the OpenStreetMap (OSM) motor-vehicle road-network specification to stdout",
    "S": "prints the GTFS Schedule feed and service-day specification to stdout",
    "N4": "prints the ECMWF ERA5 / ERA5-Land precipitation NetCDF specification to stdout",
}

NEUTRAL_TOOL_POINTERS: dict[str, str] = {
    "R": TOOL_IO_SIGNATURES["radiometry.py"],
    "N": TOOL_IO_SIGNATURES["osm_graph.py"],
    "S": TOOL_IO_SIGNATURES["gtfs_service.py"],
    "N4": TOOL_IO_SIGNATURES["deaccumulate.py"],
}


def capsule_sha256(family: str) -> str:
    return hashlib.sha256(CAPSULES[family].encode("utf-8")).hexdigest()


def format_tool_pointer(tool_names: list[str], *, family: str | None = None) -> str:
    """Uniform neutral pointer template across ALL passive and active RQ2 arms."""
    base_fam = ("R" if family == "R_oos" else family) if family is not None else None
    lines = ["", "Workspace Tools (check available /work/tools/*.py with --help before writing custom data loaders):"]
    for name in tool_names:
        if name == "domain_ref.py" and base_fam in DOMAIN_REF_SIGNATURES:
            sig = DOMAIN_REF_SIGNATURES[base_fam]
        else:
            sig = TOOL_IO_SIGNATURES[name]
        lines.append(
            f"- `/work/tools/{name}`: {sig}. Run `python3 /work/tools/{name} --help` for usage."
        )
    return "\n".join(lines) + "\n"
