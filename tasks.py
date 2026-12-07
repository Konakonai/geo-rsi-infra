"""Task registry for executable geospatial workflow benchmarks (zero-leakage paths)."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent
GWB_ROOT = Path(os.environ.get("GWB_ROOT", str(REPO_ROOT.parent / "gis-workflow-bench")))


@dataclass(frozen=True)
class TaskSpec:
    name: str
    family: str
    instance_dir: Path
    prompt_path: Path
    input_data_dir: Path


TASKS: dict[str, TaskSpec] = {
    "t02_control": TaskSpec(
        name="t02_control",
        family="raster_s2",
        instance_dir=GWB_ROOT / "tasks/t02_park_ndvi/instances/vienna",
        prompt_path=GWB_ROOT / "tasks/t02_park_ndvi/instances/vienna/input/prompt.md",
        input_data_dir=GWB_ROOT / "tasks/t02_park_ndvi/instances/vienna/input/data",
    ),
    "t02_probe_offset": TaskSpec(
        name="t02_probe_offset",
        family="raster_s2",
        instance_dir=GWB_ROOT / "tasks/t02_park_ndvi/instances/vienna",
        prompt_path=GWB_ROOT / "tasks/t02_park_ndvi/instances/vienna/prompts/probe_offset.md",
        input_data_dir=GWB_ROOT / "tasks/t02_park_ndvi/instances/vienna/input/data",
    ),
    "t01b_ctrl": TaskSpec(
        name="t01b_ctrl",
        family="gtfs_vector",
        instance_dir=GWB_ROOT / "tasks/t01b_transit_quality/instances/vienna",
        prompt_path=GWB_ROOT / "tasks/t01b_transit_quality/controls/last_stop_stated/prompt.md",
        input_data_dir=GWB_ROOT / "tasks/t01b_transit_quality/instances/vienna/input/data",
    ),
    "t01c_calendar": TaskSpec(
        name="t01c_calendar",
        family="gtfs_vector",
        instance_dir=GWB_ROOT / "tasks/t01c_transit_quality/probes/calendar",
        prompt_path=GWB_ROOT / "tasks/t01c_transit_quality/probes/calendar/input/prompt.md",
        input_data_dir=GWB_ROOT / "tasks/t01c_transit_quality/probes/calendar/input/data",
    ),
    "t01c_probe_oneway": TaskSpec(
        name="t01c_probe_oneway",
        family="osm_network",
        instance_dir=GWB_ROOT / "tasks/t01c_transit_quality/network/vienna",
        prompt_path=GWB_ROOT / "tasks/t01c_transit_quality/network/vienna/prompts/probe_oneway.md",
        input_data_dir=GWB_ROOT / "tasks/t01c_transit_quality/network/vienna/input/data",
    ),
    "t01c_probe_topology": TaskSpec(
        name="t01c_probe_topology",
        family="osm_network",
        instance_dir=GWB_ROOT / "tasks/t01c_transit_quality/network/vienna",
        prompt_path=GWB_ROOT / "tasks/t01c_transit_quality/network/vienna/prompts/probe_topology.md",
        input_data_dir=GWB_ROOT / "tasks/t01c_transit_quality/network/vienna/input/data",
    ),
}
