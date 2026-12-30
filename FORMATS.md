# Files and formats

## How the program is started

One file, `model_run.py`, for 64-bit Python 3.14 on Windows (code written for 3.13 is also fine). It may use only the standard library, NumPy and Numba.

    python model_run.py --inputs INPUT_FOLDER --outputs OUTPUT_FOLDER [--threads N]

- It reads only INPUT_FOLDER and the river files named in `rivers.csv`. It writes only into OUTPUT_FOLDER.
- It uses no network, starts no other program or process, and deletes nothing. For parallel work use Numba threads (`prange`), not `multiprocessing`.
- **It must be able to continue.** Write each result table under a temporary name ending in `.part`, then rename it. When started again, skip tables that exist.
- Print one line for each finished table: run, river position, flow input, seconds. Never print flow values.
- Speed matters: the full job is about 4 × 10¹² design-hours. Use compiled Numba loops over designs, years and hours, and keep memory below 6 GB.
- Exit code 0 only if everything asked for in `runs.csv` is complete.

## Input files

All are comma-separated text. Numbers use a decimal point.

**`runs.csv`**, with a header line, one line for each run:

| Column | Meaning |
|---|---|
| run | R01, R02, … |
| group | G01, G02, …; runs of one group differ only in their rivers |
| rivers | positions of the rivers in `rivers.csv`, separated by `;`, in the order to be used |
| mean_flow_m3s | mean flow of the run |
| demand | `crest` or `homer` |
| flow_inputs | names from Section 2.4 of the specification, separated by `;` |
| grid | `primary` or `E1` |
| take_fraction | τ |
| generator_efficiency | ηg |
| hof_exceedance_percent, hof_minimum_m3s | hands-off flow rule |

**`rivers.csv`**, with a header line: `position,name,file`. The file is a path, either full or relative to INPUT_FOLDER.

**River files:** some header lines, then one line for each day, `YYYY-MM-DD,flow` in m³/s. There may be an extra column after the flow; ignore it. The flow may be empty. Header lines do not start with a date of this form.

**`demand_crest.csv`, `demand_homer.csv`:** no header, 8,760 lines (hours, from 1 January 00:00) and 60 columns (generated years), kW.

**`pv_crest.csv`, `pv_homer.csv`:** the same shape, DC power of 1 kW of PV, kW.

**`outages.csv`:** no header, 365 lines (days) and 60 columns; 1 = turbine available, 0 = out of service.

## Output files

All with a header line and at least 12 significant digits.

**`tables/RUN_POSITION_INPUT.csv`**, for example `tables/R01_2_day.csv`, one for each run, river and flow input. One line for each design, in the order of the design numbers:

    design,hydro_kWh,pv_kWh,demand_kWh,unmet_kWh,served_kWh,unmet_hours,battery_out_kWh

**`designs_primary.csv`, `designs_E1.csv`** (only the grids used):

    design,flow_Ls,diameter_mm,battery_kWh,pv_kW,converter_kW

**`choices.csv`**, one line for each group, basis, river, flow input and objective:

    group,basis,position,flow_input,objective,feasible,design,unmet_own,unmet_day,cost_own,cost_day

objective is 15, 10 or 0. feasible is 1 or 0; with 0 leave the last five fields empty. Shares are in %, costs in GBP per kWh.

**`robust.csv`**, one line for each group and basis:

    group,basis,design,cost,diesel_only
