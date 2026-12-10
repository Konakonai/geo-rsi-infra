"""Task registry for geo-bench-5 (3 train + 2 held-out) and legacy Vienna tasks."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent
GWB_ROOT = Path(os.environ.get("GWB_ROOT", str(REPO_ROOT.parent / "gis-workflow-bench")))
CASES_ROOT = REPO_ROOT / "benchmarks" / "cases"


@dataclass(frozen=True)
class TaskSpec:
    name: str
    family: str
    split: str  # "train", "heldout", or "legacy"
    instance_dir: Path
    prompt_path: Path
    input_data_dir: Path
    use_unified_scorer: bool = True


def _case(name: str, family: str, split: str) -> TaskSpec:
    cdir = CASES_ROOT / name
    return TaskSpec(
        name=name,
        family=family,
        split=split,
        instance_dir=cdir,
        prompt_path=cdir / "input" / "prompt.md",
        input_data_dir=cdir / "input" / "data",
        use_unified_scorer=True,
    )


TASKS: dict[str, TaskSpec] = {
    # --- geo-bench-5: 3 Train + 2 Strictly Held-Out ---
    "c01_park_ndvi": _case("c01_park_ndvi", "raster_s2", "train"),
    "c02_metro_walk15": _case("c02_metro_walk15", "osm_network", "train"),
    "c03_flood_dem": _case("c03_flood_dem", "dem_terrain", "train"),
    "c04_change_ndvi": _case("c04_change_ndvi", "raster_multitemporal", "heldout"),
    "c05_pop_equity": _case("c05_pop_equity", "population_equity", "heldout"),
    # --- Legacy gis-workflow-bench tasks (backward compatible) ---
    "t02_control": TaskSpec(
        name="t02_control",
        family="raster_s2",
        split="legacy",
        instance_dir=GWB_ROOT / "tasks/t02_park_ndvi/instances/vienna",
        prompt_path=GWB_ROOT / "tasks/t02_park_ndvi/instances/vienna/input/prompt.md",
        input_data_dir=GWB_ROOT / "tasks/t02_park_ndvi/instances/vienna/input/data",
        use_unified_scorer=False,
    ),
    "t02_probe_offset": TaskSpec(
        name="t02_probe_offset",
        family="raster_s2",
        split="legacy",
        instance_dir=GWB_ROOT / "tasks/t02_park_ndvi/instances/vienna",
        prompt_path=GWB_ROOT / "tasks/t02_park_ndvi/instances/vienna/prompts/probe_offset.md",
        input_data_dir=GWB_ROOT / "tasks/t02_park_ndvi/instances/vienna/input/data",
        use_unified_scorer=False,
    ),
    "t01c_calendar": TaskSpec(
        name="t01c_calendar",
        family="gtfs_vector",
        split="legacy",
        instance_dir=GWB_ROOT / "tasks/t01c_transit_quality/probes/calendar",
        prompt_path=GWB_ROOT / "tasks/t01c_transit_quality/probes/calendar/input/prompt.md",
        input_data_dir=GWB_ROOT / "tasks/t01c_transit_quality/probes/calendar/input/data",
        use_unified_scorer=False,
    ),
    "t01c_probe_oneway": TaskSpec(
        name="t01c_probe_oneway",
        family="osm_network",
        split="legacy",
        instance_dir=GWB_ROOT / "tasks/t01c_transit_quality/network/vienna",
        prompt_path=GWB_ROOT / "tasks/t01c_transit_quality/network/vienna/prompts/probe_oneway.md",
        input_data_dir=GWB_ROOT / "tasks/t01c_transit_quality/network/vienna/input/data",
        use_unified_scorer=False,
    ),
    "t01c_probe_topology": TaskSpec(
        name="t01c_probe_topology",
        family="osm_network",
        split="legacy",
        instance_dir=GWB_ROOT / "tasks/t01c_transit_quality/network/vienna",
        prompt_path=GWB_ROOT / "tasks/t01c_transit_quality/network/vienna/prompts/probe_topology.md",
        input_data_dir=GWB_ROOT / "tasks/t01c_transit_quality/network/vienna/input/data",
        use_unified_scorer=False,
    ),
}

TRAIN_CASES = ["c01_park_ndvi", "c02_metro_walk15", "c03_flood_dem"]
HELDOUT_CASES = ["c04_change_ndvi", "c05_pop_equity"]
