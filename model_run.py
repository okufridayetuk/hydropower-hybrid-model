#!/usr/bin/env python3
"""Hydro, PV, battery and diesel model.

Implemented from SPECIFICATION.md, FORMATS.md and the clarifying answers
supplied with them.  Only the Python standard library, NumPy and Numba are
used.  Parallelism is Numba threading over designs; no other process is
started.
"""

import argparse
import csv
import math
import os
import re
import sys
import time
from dataclasses import dataclass
from datetime import date, timedelta
from pathlib import Path

import numpy as np
from numba import get_num_threads, njit, prange, set_num_threads


# Specification section 1: constants.
GRAVITY = 9.81
GROSS_HEAD = 25.0
PENSTOCK_LENGTH = 162.2
ROUGHNESS_M = 0.045e-3  # 0.045 mm, converted to metres.
KINEMATIC_VISCOSITY = 1.003e-6
BATTERY_EFFICIENCY = 0.975
CONVERTER_EFFICIENCY = 0.95
BATTERY_FLOOR_FRACTION = 0.10
BATTERY_POWER_PER_KWH = 0.3336062176165803
MONTH_DAYS = (31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31)
FLOW_INPUT_NAMES = ("day", "week", "month", "year", "clim")

TABLE_HEADER = (
    "design,hydro_kWh,pv_kWh,demand_kWh,unmet_kWh,served_kWh,"
    "unmet_hours,battery_out_kWh"
)
DESIGNS_HEADER = "design,flow_Ls,diameter_mm,battery_kWh,pv_kW,converter_kW"
CHOICES_HEADER = (
    "group,basis,position,flow_input,objective,feasible,design,"
    "unmet_own,unmet_day,cost_own,cost_day"
)
ROBUST_HEADER = "group,basis,design,cost,diesel_only"


class ModelError(Exception):
    """A clear, user-facing error."""


class CheckError(ModelError):
    """One of the specification section 10 checks failed."""


@dataclass(frozen=True)
class Run:
    run: str
    group: str
    rivers: tuple[int, ...]
    mean_flow: float
    demand: str
    flow_inputs: tuple[str, ...]
    grid: str
    take_fraction: float
    generator_efficiency: float
    hof_exceedance_percent: float
    hof_minimum: float

    @property
    def settings(self):
        """All settings that must agree within a group (rivers excluded)."""
        return (
            self.mean_flow,
            self.demand,
            self.flow_inputs,
            self.grid,
            self.take_fraction,
            self.generator_efficiency,
            self.hof_exceedance_percent,
            self.hof_minimum,
        )


@dataclass
class Grid:
    name: str
    flow_ls: np.ndarray
    diameter_mm: np.ndarray
    battery_kwh: np.ndarray
    pv_kw: np.ndarray
    converter_kw: np.ndarray
    combo_index: np.ndarray
    combo_flow_m3s: np.ndarray
    combo_diameter_m: np.ndarray
    combo_friction_loss: np.ndarray
    design_flow_m3s: np.ndarray
    design_diameter_m: np.ndarray
    design_friction_loss: np.ndarray
    eligible: np.ndarray

    @property
    def size(self):
        return int(self.flow_ls.size)


def parse_finite_float(text, context):
    try:
        value = float(text)
    except (TypeError, ValueError):
        raise ModelError(f"{context}: expected a number") from None
    if not math.isfinite(value):
        raise ModelError(f"{context}: expected a finite number")
    return value


def parse_int(text, context):
    try:
        return int(text)
    except (TypeError, ValueError):
        raise ModelError(f"{context}: expected an integer") from None


def read_csv_rows(path, required_columns, label):
    if not path.is_file():
        raise ModelError(f"{label} not found: {path}")
    try:
        with path.open(newline="", encoding="utf-8-sig") as handle:
            reader = csv.DictReader(handle)
            if reader.fieldnames is None:
                raise ModelError(f"{label} has no header line: {path}")
            fieldnames = [name.strip() for name in reader.fieldnames]
            if len(set(fieldnames)) != len(fieldnames):
                raise ModelError(f"{label} has a duplicated column name: {path}")
            missing = [name for name in required_columns if name not in fieldnames]
            if missing:
                raise ModelError(
                    f"{label} is missing column(s) {', '.join(missing)}: {path}"
                )
            rows = []
            for raw_row in reader:
                if raw_row is None:
                    continue
                row = {}
                empty = True
                for key, value in raw_row.items():
                    if key is None:
                        continue
                    clean_value = "" if value is None else value.strip()
                    row[key.strip()] = clean_value
                    if clean_value:
                        empty = False
                if not empty:
                    rows.append(row)
    except OSError as exc:
        raise ModelError(f"cannot read {label} {path}: {exc}") from None
    return rows


def read_runs(inputs):
    required = (
        "run",
        "group",
        "rivers",
        "mean_flow_m3s",
        "demand",
        "flow_inputs",
        "grid",
        "take_fraction",
        "generator_efficiency",
        "hof_exceedance_percent",
        "hof_minimum_m3s",
    )
    rows = read_csv_rows(inputs / "runs.csv", required, "runs.csv")
    if not rows:
        raise ModelError("runs.csv contains no runs")

    runs = []
    seen_run_ids = set()
    for line_number, row in enumerate(rows, start=2):
        context = f"runs.csv line {line_number}"
        run_id = row["run"]
        group = row["group"]
        if not run_id or not group:
            raise ModelError(f"{context}: run and group must not be empty")
        if run_id in seen_run_ids:
            raise ModelError(f"{context}: duplicated run {run_id}")
        seen_run_ids.add(run_id)

        river_text = [part.strip() for part in row["rivers"].split(";")]
        if not river_text or any(not part for part in river_text):
            raise ModelError(f"{context}: rivers must list at least one position")
        rivers = tuple(
            parse_int(part, f"{context}, rivers") for part in river_text
        )

        flow_inputs = tuple(
            part.strip() for part in row["flow_inputs"].split(";") if part.strip()
        )
        if not flow_inputs:
            raise ModelError(f"{context}: flow_inputs must not be empty")
        if len(set(flow_inputs)) != len(flow_inputs):
            raise ModelError(f"{context}: flow_inputs contains a duplicate")
        unknown = [name for name in flow_inputs if name not in FLOW_INPUT_NAMES]
        if unknown:
            raise ModelError(
                f"{context}: unknown flow input(s) {', '.join(unknown)}"
            )
        if "day" not in flow_inputs:
            raise ModelError(f"{context}: flow_inputs must include day")

        demand = row["demand"]
        if demand not in ("crest", "homer"):
            raise ModelError(f"{context}: demand must be crest or homer")
        grid = row["grid"]
        if grid not in ("primary", "E1"):
            raise ModelError(f"{context}: grid must be primary or E1")

        hof_exceedance = parse_finite_float(
            row["hof_exceedance_percent"], f"{context}, hof_exceedance_percent"
        )
        if not 0.0 <= hof_exceedance <= 100.0:
            raise ModelError(
                f"{context}: hof_exceedance_percent must be between 0 and 100"
            )

        runs.append(
            Run(
                run=run_id,
                group=group,
                rivers=rivers,
                mean_flow=parse_finite_float(
                    row["mean_flow_m3s"], f"{context}, mean_flow_m3s"
                ),
                demand=demand,
                flow_inputs=flow_inputs,
                grid=grid,
                take_fraction=parse_finite_float(
                    row["take_fraction"], f"{context}, take_fraction"
                ),
                generator_efficiency=parse_finite_float(
                    row["generator_efficiency"],
                    f"{context}, generator_efficiency",
                ),
                hof_exceedance_percent=hof_exceedance,
                hof_minimum=parse_finite_float(
                    row["hof_minimum_m3s"], f"{context}, hof_minimum_m3s"
                ),
            )
        )
    return runs


def group_runs(runs):
    """Return groups in first-appearance order and validate section 9."""
    groups = []
    by_name = {}
    for run in runs:
        if run.group not in by_name:
            by_name[run.group] = []
            groups.append((run.group, by_name[run.group]))
        by_name[run.group].append(run)

    for group, members in groups:
        settings = members[0].settings
        for run in members[1:]:
            if run.settings != settings:
                raise ModelError(
                    f"group {group}: runs differ in settings other than rivers"
                )
        positions = [position for run in members for position in run.rivers]
        if len(positions) != 8 or len(set(positions)) != 8:
            raise ModelError(
                f"group {group}: each of eight river positions must occur "
                "exactly once"
            )
    return groups


def read_rivers(inputs):
    rows = read_csv_rows(
        inputs / "rivers.csv", ("position", "name", "file"), "rivers.csv"
    )
    if not rows:
        raise ModelError("rivers.csv contains no rivers")
    rivers = {}
    for line_number, row in enumerate(rows, start=2):
        context = f"rivers.csv line {line_number}"
        position = parse_int(row["position"], f"{context}, position")
        if position in rivers:
            raise ModelError(f"{context}: duplicated position {position}")
        if not row["file"]:
            raise ModelError(f"{context}: file must not be empty")
        path = Path(row["file"])
        if not path.is_absolute():
            path = inputs / path
        rivers[position] = path
    return rivers


def load_matrix(path, rows, columns, label):
    if not path.is_file():
        raise ModelError(f"{label} not found: {path}")
    try:
        matrix = np.loadtxt(path, delimiter=",", dtype=np.float64, ndmin=2)
    except (OSError, ValueError) as exc:
        raise ModelError(f"cannot read {label} {path}: {exc}") from None
    if matrix.shape != (rows, columns):
        raise ModelError(
            f"{label} must have shape {rows} x {columns}, "
            f"but has shape {matrix.shape[0]} x {matrix.shape[1]}: {path}"
        )
    if not np.all(np.isfinite(matrix)):
        raise ModelError(f"{label} contains a non-finite value: {path}")
    return matrix


class InputData:
    """Demand, PV and outage arrays, loaded only when needed."""

    def __init__(self, inputs):
        self.inputs = inputs
        self._profiles = {}
        self._outages = None

    def profile(self, demand_name):
        """Return (demand, pv), each with shape (60 years, 8760 hours)."""
        if demand_name not in self._profiles:
            demand = load_matrix(
                self.inputs / f"demand_{demand_name}.csv",
                8760,
                60,
                f"demand_{demand_name}.csv",
            )
            pv = load_matrix(
                self.inputs / f"pv_{demand_name}.csv",
                8760,
                60,
                f"pv_{demand_name}.csv",
            )
            # Transpose once so each generated year is contiguous for Numba.
            self._profiles[demand_name] = (
                np.ascontiguousarray(demand.T),
                np.ascontiguousarray(pv.T),
            )
        return self._profiles[demand_name]

    def outages(self):
        """Return outages with shape (60 years, 365 days)."""
        if self._outages is None:
            outages = load_matrix(
                self.inputs / "outages.csv", 365, 60, "outages.csv"
            )
            if not np.all((outages == 0.0) | (outages == 1.0)):
                raise ModelError("outages.csv must contain only 0 and 1")
            self._outages = np.ascontiguousarray(outages.T)
        return self._outages


DATE_LINE = re.compile(r"^(\d{4})-(\d{2})-(\d{2})(?:,|$)")


def read_river_years(path, position):
    """Specification section 2.1: return kept years x 365 daily flows."""
    if not path.is_file():
        raise ModelError(f"river file for position {position} not found: {path}")

    entries = {}
    try:
        with path.open(encoding="utf-8-sig") as handle:
            for line in handle:
                line = line.strip()
                match = DATE_LINE.match(line)
                if match is None:
                    continue  # A header line.
                try:
                    day = date(
                        int(match.group(1)),
                        int(match.group(2)),
                        int(match.group(3)),
                    )
                except ValueError:
                    raise ModelError(
                        f"river file for position {position} contains an "
                        "invalid date"
                    ) from None
                parts = line.split(",", 2)
                flow_text = parts[1].strip() if len(parts) > 1 else ""
                try:
                    flow = float(flow_text)
                except ValueError:
                    flow = math.nan
                if not math.isfinite(flow):
                    flow = math.nan
                # If a date occurs twice, the last entry is used.
                entries[day.toordinal()] = flow
    except OSError as exc:
        raise ModelError(
            f"cannot read river file for position {position} {path}: {exc}"
        ) from None

    if not entries:
        raise ModelError(f"river file for position {position} contains no days")

    anchor_ordinals = np.array(
        sorted(ordinal for ordinal, flow in entries.items() if math.isfinite(flow)),
        dtype=np.int64,
    )
    if anchor_ordinals.size == 0:
        raise ModelError(
            f"river file for position {position} contains no valid flows"
        )
    anchor_values = np.array(
        [entries[int(ordinal)] for ordinal in anchor_ordinals], dtype=np.float64
    )

    first_year = date.fromordinal(min(entries)).year
    last_year = date.fromordinal(max(entries)).year
    kept_rows = []

    for year in range(first_year, last_year + 1):
        ordinals = []
        current = date(year, 1, 1)
        while current.year == year:
            if not (current.month == 2 and current.day == 29):
                ordinals.append(current.toordinal())
            current += timedelta(days=1)
        # ordinals now has the 365 model days of this calendar year.
        values = np.array(
            [entries.get(ordinal, math.nan) for ordinal in ordinals],
            dtype=np.float64,
        )
        if np.count_nonzero(np.isfinite(values)) < 335:
            continue

        drop_year = False
        for index, ordinal in enumerate(ordinals):
            if math.isfinite(values[index]):
                continue
            insertion = int(np.searchsorted(anchor_ordinals, ordinal))
            if insertion == 0 or insertion == anchor_ordinals.size:
                # No valid day before or after it in the whole record.
                drop_year = True
                break
            before_ordinal = int(anchor_ordinals[insertion - 1])
            after_ordinal = int(anchor_ordinals[insertion])
            before_value = float(anchor_values[insertion - 1])
            after_value = float(anchor_values[insertion])
            fraction = (ordinal - before_ordinal) / (
                after_ordinal - before_ordinal
            )
            values[index] = before_value + fraction * (
                after_value - before_value
            )
        if not drop_year:
            kept_rows.append(values)

    if not kept_rows:
        raise ModelError(f"river position {position} has no kept years")
    if len(kept_rows) > 60:
        raise ModelError(
            f"river position {position} has more than 60 kept years"
        )
    return np.ascontiguousarray(np.vstack(kept_rows), dtype=np.float64)


def hands_off_flow(scaled_daily, run):
    """Specification section 2.3, using the stated percentile rule."""
    values = np.sort(scaled_daily, axis=None)
    n = values.size
    p = 1.0 - run.hof_exceedance_percent / 100.0
    k = 1.0 + (n - 1) * p  # One-based position.
    lower = int(math.floor(k))
    upper = int(math.ceil(k))
    if lower == upper:
        percentile = float(values[lower - 1])
    else:
        fraction = k - lower
        percentile = float(
            values[lower - 1] + fraction * (values[upper - 1] - values[lower - 1])
        )
    return max(percentile, run.hof_minimum)


def build_flow_input(name, scaled_daily):
    """Specification section 2.4."""
    years = scaled_daily.shape[0]
    if name == "day":
        return scaled_daily
    result = np.empty_like(scaled_daily)
    if name == "week":
        # 52 seven-day blocks, then 31 December on its own.
        blocks = scaled_daily[:, :364].reshape(years, 52, 7).mean(axis=2)
        result[:, :364] = np.repeat(blocks, 7, axis=1)
        result[:, 364] = scaled_daily[:, 364]
    elif name == "month":
        start = 0
        for days in MONTH_DAYS:
            result[:, start : start + days] = scaled_daily[
                :, start : start + days
            ].mean(axis=1, keepdims=True)
            start += days
    elif name == "year":
        result[:, :] = scaled_daily.mean(axis=1, keepdims=True)
    elif name == "clim":
        start = 0
        for days in MONTH_DAYS:
            result[:, start : start + days] = scaled_daily[
                :, start : start + days
            ].mean()
            start += days
    else:  # Guarded when runs.csv is read.
        raise ModelError(f"unknown flow input {name}")
    return np.ascontiguousarray(result)


class PreparedRiver:
    """Scaled daily flow for one run/river, with flow inputs built on demand."""

    def __init__(self, raw_years, run, position):
        raw_mean = float(np.mean(raw_years))
        if raw_mean == 0.0:
            raise ModelError(
                f"river position {position}: mean flow is zero, so it "
                "cannot be scaled"
            )
        self.scaled_daily = np.ascontiguousarray(
            raw_years * (run.mean_flow / raw_mean), dtype=np.float64
        )
        self.daily_mean = float(np.mean(self.scaled_daily))
        self.hands_off = hands_off_flow(self.scaled_daily, run)
        self._flow_inputs = {}

    def flow_input(self, name):
        if name not in self._flow_inputs:
            flow = build_flow_input(name, self.scaled_daily)
            flow_mean = float(np.mean(flow))
            if abs(flow_mean - self.daily_mean) > 1e-9 * abs(self.daily_mean):
                raise CheckError(
                    f"flow input {name} does not have the same mean as "
                    "the scaled daily table"
                )
            self._flow_inputs[name] = flow
        return self._flow_inputs[name]


def friction_loss(design_flow, diameter):
    """Specification section 3.2: Darcy-Weisbach and Colebrook."""
    velocity = 4.0 * design_flow / (math.pi * diameter * diameter)
    reynolds = velocity * diameter / KINEMATIC_VISCOSITY
    roughness_term = ROUGHNESS_M / (3.7 * diameter)
    reynolds_term = 2.51 / reynolds
    if roughness_term >= 1.0:
        raise ModelError("Colebrook equation has no positive solution")

    # Solve for y = 1/sqrt(f):  y + 2*log10(a + b*y) = 0.  The left side
    # increases with y, so bisection reaches a root converged in double
    # precision (a plain fixed-point iteration in f can cycle between
    # neighbouring doubles).
    def residual(y):
        return y + 2.0 * math.log10(roughness_term + reynolds_term * y)

    low = 0.0
    high = 1.0
    while residual(high) < 0.0:
        high *= 2.0
        if high > 1e6:
            raise ModelError("Colebrook equation has no positive solution")
    while True:
        middle = 0.5 * (low + high)
        if middle == low or middle == high:
            break
        if residual(middle) < 0.0:
            low = middle
        else:
            high = middle
    y = low if abs(residual(low)) <= abs(residual(high)) else high
    factor = 1.0 / (y * y)
    return factor * (PENSTOCK_LENGTH / diameter) * velocity * velocity / (
        2.0 * GRAVITY
    )


def make_grid(name):
    """Specification section 7, in the stated design-number order."""
    flows_ls = (
        15.0, 17.5, 20.0, 22.5, 25.0, 27.5, 30.0, 32.5,
        35.0, 37.5, 40.0, 45.0, 50.0, 60.0, 80.0, 105.0,
    )
    diameters_mm = (150.0, 200.0, 250.0, 300.0, 350.0)
    if name == "primary":
        battery_units = (0.0, 1.0, 2.0, 3.0, 4.0, 6.0, 8.0, 12.0)
        pv_kw_values = (0.0, 2.5, 5.0, 10.0)
        expected = 14960
    elif name == "E1":
        battery_units = tuple(0.5 * index for index in range(25))
        pv_kw_values = (0.0, 2.5, 5.0, 7.5, 10.0, 12.5, 15.0, 20.0, 25.0)
        expected = 107600
    else:
        raise ModelError(f"unknown grid {name}")
    converter_kw_values = (2.5, 5.0, 7.5, 10.0, 15.0, 20.0)

    combo_flow = []
    combo_diameter = []
    combo_loss = []
    for flow_ls in flows_ls:
        for diameter_mm in diameters_mm:
            design_flow = flow_ls / 1000.0
            diameter = diameter_mm / 1000.0
            combo_flow.append(design_flow)
            combo_diameter.append(diameter)
            combo_loss.append(friction_loss(design_flow, diameter))

    flow_list = []
    diameter_list = []
    battery_list = []
    pv_list = []
    converter_list = []
    combo_list = []

    combo = 0
    for flow_ls in flows_ls:
        for diameter_mm in diameters_mm:
            for units in battery_units:
                battery_kwh = units * 6.4
                for pv_kw in pv_kw_values:
                    if units == 0.0 and pv_kw == 0.0:
                        # One converter-0 design, in the first converter slot.
                        converters = (0.0,)
                    else:
                        converters = converter_kw_values
                    for converter_kw in converters:
                        flow_list.append(flow_ls)
                        diameter_list.append(diameter_mm)
                        battery_list.append(battery_kwh)
                        pv_list.append(pv_kw)
                        converter_list.append(converter_kw)
                        combo_list.append(combo)
            combo += 1

    if len(flow_list) != expected:
        raise CheckError(
            f"grid {name} has {len(flow_list)} designs, not {expected}"
        )

    combo_index = np.array(combo_list, dtype=np.int64)
    combo_flow_array = np.array(combo_flow, dtype=np.float64)
    combo_diameter_array = np.array(combo_diameter, dtype=np.float64)
    combo_loss_array = np.array(combo_loss, dtype=np.float64)
    design_loss = combo_loss_array[combo_index]

    return Grid(
        name=name,
        flow_ls=np.array(flow_list, dtype=np.float64),
        diameter_mm=np.array(diameter_list, dtype=np.float64),
        battery_kwh=np.ascontiguousarray(battery_list, dtype=np.float64),
        pv_kw=np.ascontiguousarray(pv_list, dtype=np.float64),
        converter_kw=np.ascontiguousarray(converter_list, dtype=np.float64),
        combo_index=np.ascontiguousarray(combo_index),
        combo_flow_m3s=combo_flow_array,
        combo_diameter_m=combo_diameter_array,
        combo_friction_loss=combo_loss_array,
        design_flow_m3s=combo_flow_array[combo_index],
        design_diameter_m=combo_diameter_array[combo_index],
        design_friction_loss=design_loss,
        eligible=design_loss <= 0.10 * GROSS_HEAD,
    )


def hydro_power(flow, hands_off, run, grid, outages_year_day):
    """Daily hydro power for each flow/diameter combination.

    Returns an array of shape (80 combinations, kept years, 365 days).
    Specification section 3.
    """
    years = flow.shape[0]
    outage = outages_year_day[:years, :]
    available = np.maximum(run.take_fraction * (flow - hands_off), 0.0)
    power = np.empty((grid.combo_flow_m3s.size, years, 365), dtype=np.float64)
    for combo in range(grid.combo_flow_m3s.size):
        design_flow = float(grid.combo_flow_m3s[combo])
        loss = float(grid.combo_friction_loss[combo])
        taken = np.minimum(available, design_flow)
        x = taken / design_flow
        r = 1.0 - x
        efficiency = np.where(
            x < 0.10,
            0.0,
            np.maximum(0.0, 0.79 - 0.15 * r - 1.37 * r**14),
        )
        # A negative value is carried through exactly as specified.
        power[combo] = (
            9.81
            * taken
            * (GROSS_HEAD - loss * x * x)
            * efficiency
            * run.generator_efficiency
            * outage
        )
    return np.ascontiguousarray(power)


@njit(parallel=True, cache=False)
def simulate_designs(
    combo_index,
    battery_kwh,
    pv_kw,
    converter_kw,
    floor_kwh,
    power_limit_kw,
    check_stored,
    hydro,
    demand,
    pv_unit,
    work,
    stored_violation,
    block_size,
):
    """Hourly energy balance, specification section 4.

    Designs are processed in blocks, in parallel with Numba threads.  Within
    a block the hour loop is outside the design loop, so demand and PV for
    an hour are scalars and each design's state and totals stay in cache.
    Both section 4 cases are evaluated for an hour and the applicable one
    is selected; this is the same arithmetic as branching first, and the
    discarded case has no effect.

    work columns 0 to 3 receive the yearly means of unmet energy, served
    energy, unmet hours and energy taken out of the battery store.
    Columns 4 and 5 are scratch space for stored energy and the day's
    hydro power.  The other yearly results do not depend on the hourly
    battery state and are assembled by the caller.
    """
    years = demand.shape[0]
    designs = combo_index.shape[0]
    eta_b = 0.975
    eta_c = 0.95
    inv_eta_b = 1.0 / eta_b
    inv_eta_c = 1.0 / eta_c
    threshold = 1e-9
    blocks = (designs + block_size - 1) // block_size

    for block in prange(blocks):
        first_design = block * block_size
        last_design = first_design + block_size
        if last_design > designs:
            last_design = designs

        for design in range(first_design, last_design):
            work[design, 0] = 0.0
            work[design, 1] = 0.0
            work[design, 2] = 0.0
            work[design, 3] = 0.0

        for year in range(years):
            # The battery starts every year full.
            for design in range(first_design, last_design):
                work[design, 4] = battery_kwh[design]

            for day in range(365):
                for design in range(first_design, last_design):
                    work[design, 5] = hydro[combo_index[design], year, day]
                first_hour = day * 24

                for hour_of_day in range(24):
                    hour = first_hour + hour_of_day
                    load = demand[year, hour]
                    pv_unit_value = pv_unit[year, hour]

                    for design in range(first_design, last_design):
                        stored = work[design, 4]
                        hydro_kw = work[design, 5]
                        battery = battery_kwh[design]
                        converter = converter_kw[design]
                        floor = floor_kwh[design]
                        power_limit = power_limit_kw[design]
                        pv_dc = pv_kw[design] * pv_unit_value
                        gap = load - hydro_kw

                        # Case B: demand is larger than hydro.
                        # B1: PV through the converter.
                        pv_ac = pv_dc * eta_c
                        if pv_ac > gap:
                            pv_ac = gap
                        if pv_ac > converter:
                            pv_ac = converter

                        # B2: battery through the converter.
                        remaining = gap - pv_ac
                        converter_left = converter - pv_ac
                        battery_dc = remaining
                        if converter_left < battery_dc:
                            battery_dc = converter_left
                        battery_dc *= inv_eta_c
                        max_discharge = (stored - floor) * eta_b
                        if battery_dc > max_discharge:
                            battery_dc = max_discharge
                        if battery_dc > power_limit:
                            battery_dc = power_limit
                        if battery_dc < 0.0:
                            battery_dc = 0.0
                        if remaining <= threshold or converter_left <= threshold:
                            battery_dc = 0.0
                        from_store = battery_dc * inv_eta_b
                        stored_b = stored - from_store
                        battery_ac = battery_dc * eta_c

                        # B3: unmet demand.
                        unmet = gap - pv_ac - battery_ac
                        unmet_increment = unmet if unmet > threshold else 0.0
                        hours_increment = 1.0 if unmet > threshold else 0.0
                        served_b = hydro_kw + pv_ac + battery_ac

                        # B4: unused PV charges the battery on the DC side.
                        charge = pv_dc - pv_ac * inv_eta_c
                        capacity_left = (battery - stored_b) * inv_eta_b
                        if charge > capacity_left:
                            charge = capacity_left
                        if charge > power_limit:
                            charge = power_limit
                        stored_b += charge * eta_b

                        # Case C: hydro covers demand.
                        # C2: PV charges first.
                        charge_pv = pv_dc
                        capacity_left = (battery - stored) * inv_eta_b
                        if charge_pv > capacity_left:
                            charge_pv = capacity_left
                        if charge_pv > power_limit:
                            charge_pv = power_limit
                        stored_c = stored + charge_pv * eta_b

                        # C3: surplus hydro charges through the converter,
                        # sharing the battery power limit with PV.
                        charge_hydro = (hydro_kw - load) * eta_c
                        if charge_hydro > converter:
                            charge_hydro = converter
                        capacity_left = (battery - stored_c) * inv_eta_b
                        if charge_hydro > capacity_left:
                            charge_hydro = capacity_left
                        battery_power_left = power_limit - charge_pv
                        if charge_hydro > battery_power_left:
                            charge_hydro = battery_power_left
                        if charge_hydro < 0.0:
                            charge_hydro = 0.0
                        stored_c += charge_hydro * eta_b

                        if gap > threshold:
                            work[design, 4] = stored_b
                            work[design, 0] += unmet_increment
                            work[design, 1] += served_b
                            work[design, 2] += hours_increment
                            work[design, 3] += from_store
                        else:
                            work[design, 4] = stored_c
                            work[design, 1] += load

                        # Section 10 permits checking stored energy on a
                        # subset of designs; the caller marks every 997th.
                        if check_stored[design] and (
                            work[design, 4] < floor - 1e-6
                            or work[design, 4] > battery + 1e-6
                        ):
                            stored_violation[design] = True

        for design in range(first_design, last_design):
            work[design, 0] /= years
            work[design, 1] /= years
            work[design, 2] /= years
            work[design, 3] /= years


def served_check(results):
    demand = results[:, 2]
    difference = np.abs(results[:, 4] + results[:, 3] - demand)
    return bool(np.all(difference <= 1e-9 * np.abs(demand)))


def compute_table(run, prepared, flow_input, grid, input_data):
    flow = prepared.flow_input(flow_input)
    years = flow.shape[0]
    demand_all, pv_all = input_data.profile(run.demand)
    demand = np.ascontiguousarray(demand_all[:years, :])
    pv_unit = np.ascontiguousarray(pv_all[:years, :])
    hydro = hydro_power(
        flow, prepared.hands_off, run, grid, input_data.outages()
    )

    work = np.empty((grid.size, 6), dtype=np.float64)
    stored_violation = np.zeros(grid.size, dtype=np.bool_)
    check_stored = np.zeros(grid.size, dtype=np.bool_)
    check_stored[::997] = True
    # Enough blocks to balance the threads, without making them so small
    # that the hourly scalars are reloaded too often.  Block size does not
    # affect any design's arithmetic.
    block_size = max(
        128, min(1024, -(-grid.size // (8 * max(1, get_num_threads()))))
    )
    simulate_designs(
        grid.combo_index,
        grid.battery_kwh,
        grid.pv_kw,
        grid.converter_kw,
        np.ascontiguousarray(BATTERY_FLOOR_FRACTION * grid.battery_kwh),
        np.ascontiguousarray(BATTERY_POWER_PER_KWH * grid.battery_kwh),
        check_stored,
        hydro,
        demand,
        pv_unit,
        work,
        stored_violation,
        block_size,
    )
    simulated = work[:, :4]
    if np.any(stored_violation):
        raise CheckError(
            "stored energy left the range from 10% of rated capacity to "
            "rated capacity"
        )

    results = np.empty((grid.size, 7), dtype=np.float64)
    hydro_kwh_by_combo = hydro.sum(axis=(1, 2)) * 24.0 / years
    results[:, 0] = hydro_kwh_by_combo[grid.combo_index]
    results[:, 1] = grid.pv_kw * (pv_unit.sum() / years)
    results[:, 2] = demand.sum() / years
    results[:, 3] = simulated[:, 0]
    results[:, 4] = simulated[:, 1]
    results[:, 5] = simulated[:, 2]
    results[:, 6] = simulated[:, 3]

    if not np.all(np.isfinite(results)):
        raise CheckError("a yearly result is not finite")
    if not served_check(results):
        raise CheckError(
            "served_kWh + unmet_kWh does not equal demand_kWh within "
            "1 part in 10^9"
        )
    return results


def table_text(results):
    lines = [TABLE_HEADER]
    append = lines.append
    for index, row in enumerate(results, start=1):
        append(
            f"{index},{row[0]:.17g},{row[1]:.17g},{row[2]:.17g},"
            f"{row[3]:.17g},{row[4]:.17g},{row[5]:.17g},{row[6]:.17g}"
        )
    return "\n".join(lines) + "\n"


def write_text_atomic(path, text):
    """Write under a .part name, then rename to the final name."""
    part_path = path.with_name(path.name + ".part")
    with part_path.open("w", encoding="utf-8", newline="\n") as handle:
        handle.write(text)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(part_path, path)


def load_table(path, expected_rows):
    """Load and validate a completed result table."""
    with path.open(encoding="utf-8-sig") as handle:
        header = handle.readline().strip()
    if header != TABLE_HEADER:
        raise ModelError(f"result table has the wrong header: {path}")
    try:
        table = np.loadtxt(path, delimiter=",", dtype=np.float64, ndmin=2, skiprows=1)
    except (OSError, ValueError) as exc:
        raise ModelError(f"cannot read result table {path}: {exc}") from None
    if table.shape != (expected_rows, 8):
        raise ModelError(
            f"result table must have {expected_rows} rows and 8 columns: {path}"
        )
    if not np.all(table[:, 0] == np.arange(1, expected_rows + 1)):
        raise ModelError(f"result table designs are not in order: {path}")
    results = table[:, 1:]
    if not np.all(np.isfinite(results)):
        raise ModelError(f"result table contains a non-finite value: {path}")
    if not served_check(results):
        raise CheckError(
            f"served_kWh + unmet_kWh does not equal demand_kWh in {path}"
        )
    return results


def existing_table_is_usable(path, expected_rows):
    if not path.is_file():
        return False
    try:
        load_table(path, expected_rows)
    except (ModelError, OSError, ValueError):
        return False
    return True


# Specification section 8: costs.
DISCOUNT_RATE = 0.06
LIFE_YEARS = 25
CRF = (
    DISCOUNT_RATE
    * (1.0 + DISCOUNT_RATE) ** LIFE_YEARS
    / ((1.0 + DISCOUNT_RATE) ** LIFE_YEARS - 1.0)
)
K_EUR = 0.87 * 140.1 / 130.5
K_USD22 = 0.808 * 140.1 / 121.7
K_USD18 = 0.75 * 140.1 / 105.9
K_GBP08 = 140.1 / 84.7


def diesel_cost(unmet_kwh, unmet_hours, generator_kw):
    capital = 420.0 * K_EUR * generator_kw
    return (
        CRF * capital
        + 0.76 * (0.246 * unmet_kwh + 0.08415 * generator_kw * unmet_hours)
        + (capital / 16000.0)
        * np.maximum(unmet_hours - 16000.0 / 25.0, 0.0)
    )


@dataclass
class Costs:
    unmet_share: np.ndarray
    cost_per_served: dict
    full_supply_cost: dict


def compute_costs(results, grid, generator_efficiency, generator_kw):
    demand = results[:, 2]
    if np.any(demand <= 0.0):
        raise ModelError("demand_kWh must be positive to calculate costs")
    unmet = results[:, 3]
    served = results[:, 4]
    unmet_hours = results[:, 5]
    battery_out = results[:, 6]

    rated_power = (
        9.81
        * grid.design_flow_m3s
        * (GROSS_HEAD - grid.design_friction_loss)
        * 0.79
        * generator_efficiency
    )
    hydro_capital_a = 8000.0 + 8000.0 * rated_power

    # Basis B.  Ineligible designs may have non-positive rated power; they
    # are excluded from every choice, so give them infinite basis-B cost
    # rather than evaluating a fractional power of a negative number.
    safe_rated = np.maximum(rated_power, 0.0)
    electro_mechanical = (
        12000.0
        * (safe_rated / GROSS_HEAD**0.2) ** 0.56
        * K_GBP08
    )
    thickness_mm = np.maximum(3.0, (grid.diameter_mm + 508.0) / 400.0)
    thickness_m = thickness_mm / 1000.0
    mass_tonnes = (
        7850.0
        * math.pi
        * (grid.design_diameter_m + thickness_m)
        * thickness_m
        * PENSTOCK_LENGTH
        / 1000.0
    )
    penstock = mass_tonnes * 800.0 * K_USD18
    hydro_capital_b = 2.0 * (electro_mechanical + penstock) + 13941.0
    hydro_capital_b = np.where(rated_power > 0.0, hydro_capital_b, np.inf)

    battery = grid.battery_kwh
    converter = grid.converter_kw
    pv = grid.pv_kw
    other_capital = (
        550.0 * K_EUR * battery
        + 457.5 * K_USD22 * converter
        + 1780.0 * pv
    )

    # Battery replacements: at m, 2m, ... before year 25, at most five.
    cycles = np.zeros_like(battery)
    has_battery = battery > 0.0
    cycles[has_battery] = battery_out[has_battery] / (0.9 * battery[has_battery])
    battery_life = np.full_like(battery, 15.0)
    cycling = has_battery & (cycles > 0.0)
    battery_life[cycling] = np.minimum(15.0, 6000.0 / cycles[cycling])
    replacement_factor = np.zeros_like(battery)
    for multiple in range(1, 6):
        replacement_time = multiple * battery_life
        replacement_factor += np.where(
            has_battery & (replacement_time < 25.0),
            (1.0 + DISCOUNT_RATE) ** (-replacement_time),
            0.0,
        )
    battery_replacements = 350.0 * K_EUR * battery * replacement_factor
    converter_replacements = (
        457.5
        * K_USD22
        * converter
        * (
            (1.0 + DISCOUNT_RATE) ** -12
            + (1.0 + DISCOUNT_RATE) ** -24
        )
    )
    operation_maintenance = 2500.0 + 10.0 * K_EUR * battery + 2.0 * pv

    common = (
        other_capital
        + battery_replacements
        + converter_replacements
    )
    system_cost = {
        "A": CRF * (hydro_capital_a + common) + operation_maintenance,
        "B": CRF * (hydro_capital_b + common) + operation_maintenance,
    }
    diesel = diesel_cost(unmet, unmet_hours, generator_kw)

    cost_per_served = {}
    full_supply_cost = {}
    for basis in ("A", "B"):
        served_cost = np.full_like(demand, np.inf)
        np.divide(
            system_cost[basis],
            served,
            out=served_cost,
            where=served > 0.0,
        )
        cost_per_served[basis] = served_cost
        full_supply_cost[basis] = (system_cost[basis] + diesel) / demand

    return Costs(
        unmet_share=100.0 * unmet / demand,
        cost_per_served=cost_per_served,
        full_supply_cost=full_supply_cost,
    )


def designs_text(grid):
    lines = [DESIGNS_HEADER]
    for index in range(grid.size):
        lines.append(
            f"{index + 1},{grid.flow_ls[index]:.12g},"
            f"{grid.diameter_mm[index]:.12g},"
            f"{grid.battery_kwh[index]:.12g},"
            f"{grid.pv_kw[index]:.12g},"
            f"{grid.converter_kw[index]:.12g}"
        )
    return "\n".join(lines) + "\n"


def make_choices_and_robust(groups, grids, input_data, tables_dir):
    """Specification section 9.  Returns (choices_text, robust_text)."""
    choice_lines = [CHOICES_HEADER]
    robust_lines = [ROBUST_HEADER]

    for group, members in groups:
        settings_run = members[0]
        grid = grids[settings_run.grid]
        if not np.any(grid.eligible):
            raise ModelError(
                f"group {group}: no design passes the friction-loss rule"
            )
        demand_all, _pv_all = input_data.profile(settings_run.demand)
        generator_kw = 1.1 * float(np.max(demand_all))

        occurrences = [
            (run, position) for run in members for position in run.rivers
        ]
        records = []
        robust_sum = {
            "A": np.zeros(grid.size, dtype=np.float64),
            "B": np.zeros(grid.size, dtype=np.float64),
        }
        last_demand_kwh = None

        for occurrence_index, (run, position) in enumerate(occurrences):
            day_path = tables_dir / f"{run.run}_{position}_day.csv"
            day_results = load_table(day_path, grid.size)
            day_costs = compute_costs(
                day_results, grid, run.generator_efficiency, generator_kw
            )
            for basis in ("A", "B"):
                robust_sum[basis] += day_costs.full_supply_cost[basis]
            if occurrence_index == len(occurrences) - 1:
                last_demand_kwh = float(day_results[0, 2])

            for flow_index, flow_input in enumerate(run.flow_inputs):
                if flow_input == "day":
                    results = day_results
                    costs = day_costs
                else:
                    path = tables_dir / f"{run.run}_{position}_{flow_input}.csv"
                    results = load_table(path, grid.size)
                    costs = compute_costs(
                        results, grid, run.generator_efficiency, generator_kw
                    )

                for basis_index, basis in enumerate(("A", "B")):
                    for objective_index, objective in enumerate((15, 10, 0)):
                        if objective == 0:
                            candidates = grid.eligible
                            own_measure = costs.full_supply_cost[basis]
                            day_measure = day_costs.full_supply_cost[basis]
                        else:
                            candidates = grid.eligible & (
                                costs.unmet_share <= objective
                            )
                            own_measure = costs.cost_per_served[basis]
                            day_measure = day_costs.cost_per_served[basis]

                        sort_key = (
                            basis_index,
                            occurrence_index,
                            flow_index,
                            objective_index,
                        )
                        if not np.any(candidates):
                            records.append(
                                (
                                    sort_key,
                                    f"{group},{basis},{position},{flow_input},"
                                    f"{objective},0,,,,,",
                                )
                            )
                            continue
                        # argmin returns the first, hence lowest-numbered,
                        # design when costs are exactly equal.
                        masked = np.where(candidates, own_measure, np.inf)
                        design_index = int(np.argmin(masked))
                        records.append(
                            (
                                sort_key,
                                f"{group},{basis},{position},{flow_input},"
                                f"{objective},1,{design_index + 1},"
                                f"{costs.unmet_share[design_index]:.17g},"
                                f"{day_costs.unmet_share[design_index]:.17g},"
                                f"{own_measure[design_index]:.17g},"
                                f"{day_measure[design_index]:.17g}",
                            )
                        )

        records.sort(key=lambda item: item[0])
        choice_lines.extend(line for _key, line in records)

        if last_demand_kwh is None or last_demand_kwh <= 0.0:
            raise ModelError(
                f"group {group}: demand_kWh must be positive for diesel-only"
            )
        diesel_only = float(
            diesel_cost(last_demand_kwh, 8760.0, generator_kw)
            / last_demand_kwh
        )
        for basis in ("A", "B"):
            mean_cost = robust_sum[basis] / 8.0
            masked = np.where(grid.eligible, mean_cost, np.inf)
            design_index = int(np.argmin(masked))
            robust_lines.append(
                f"{group},{basis},{design_index + 1},"
                f"{mean_cost[design_index]:.17g},{diesel_only:.17g}"
            )

    return "\n".join(choice_lines) + "\n", "\n".join(robust_lines) + "\n"


def run_model(inputs, outputs):
    if not inputs.is_dir():
        raise ModelError(f"input folder not found: {inputs}")
    outputs.mkdir(parents=True, exist_ok=True)
    tables_dir = outputs / "tables"
    tables_dir.mkdir(parents=True, exist_ok=True)

    runs = read_runs(inputs)
    groups = group_runs(runs)
    river_paths = read_rivers(inputs)
    for run in runs:
        for position in run.rivers:
            if position not in river_paths:
                raise ModelError(
                    f"run {run.run}: river position {position} is not in "
                    "rivers.csv"
                )

    grids = {}
    for grid_name in ("primary", "E1"):
        if any(run.grid == grid_name for run in runs):
            grids[grid_name] = make_grid(grid_name)

    input_data = InputData(inputs)
    # Load the shared inputs now, so a bad file is found before simulation.
    for demand_name in sorted({run.demand for run in runs}):
        input_data.profile(demand_name)
    input_data.outages()

    referenced_positions = []
    for run in runs:
        for position in run.rivers:
            if position not in referenced_positions:
                referenced_positions.append(position)
    raw_rivers = {
        position: read_river_years(river_paths[position], position)
        for position in referenced_positions
    }

    expected_tables = []
    for run in runs:
        for position in run.rivers:
            for flow_input in run.flow_inputs:
                path = tables_dir / f"{run.run}_{position}_{flow_input}.csv"
                expected_tables.append((run, position, flow_input, path))

    to_compute = []
    skipped = 0
    for run, position, flow_input, path in expected_tables:
        if existing_table_is_usable(path, grids[run.grid].size):
            skipped += 1
        else:
            to_compute.append((run, position, flow_input, path))
    print(f"Skipped {skipped} table" + ("" if skipped == 1 else "s"), flush=True)

    prepared_key = None
    prepared = None
    for run, position, flow_input, path in to_compute:
        started = time.perf_counter()
        key = (run.run, position)
        if key != prepared_key:
            prepared = PreparedRiver(raw_rivers[position], run, position)
            prepared_key = key
        results = compute_table(
            run, prepared, flow_input, grids[run.grid], input_data
        )
        write_text_atomic(path, table_text(results))
        seconds = time.perf_counter() - started
        print(f"{run.run} {position} {flow_input} {seconds:.3f}", flush=True)

    choices_text, robust_text = make_choices_and_robust(
        groups, grids, input_data, tables_dir
    )
    for grid_name in ("primary", "E1"):
        if grid_name in grids:
            write_text_atomic(
                outputs / f"designs_{grid_name}.csv",
                designs_text(grids[grid_name]),
            )
    write_text_atomic(outputs / "choices.csv", choices_text)
    write_text_atomic(outputs / "robust.csv", robust_text)


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--inputs", required=True, help="input folder")
    parser.add_argument("--outputs", required=True, help="output folder")
    parser.add_argument("--threads", type=int, default=None, help="Numba threads")
    args = parser.parse_args(argv)

    try:
        if args.threads is not None:
            if args.threads < 1:
                raise ModelError("--threads must be at least 1")
            try:
                set_num_threads(args.threads)
            except Exception as exc:
                raise ModelError(f"cannot set --threads {args.threads}: {exc}") from None
        run_model(Path(args.inputs), Path(args.outputs))
    except CheckError as exc:
        print(f"Check failed: {exc}", file=sys.stderr)
        return 1
    except ModelError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    except OSError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
