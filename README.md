# Hydropower Hybrid Model

A Python model for sizing and testing small off grid hydro, solar PV, battery and diesel systems hour by hour.

## Problem

Design tools often use monthly river flow. Monthly means can hide low flow days and dry years, so a system can look more reliable than daily flow shows.

## What this model does

The model sizes many hydro, PV, battery, converter and diesel designs on coarse river flow inputs, then runs the same designs on daily river flow. It reports yearly energy results, costs, chosen designs and a robust design.

Flow inputs include climatology, yearly, monthly, weekly and daily means with the same long term mean.

## Requirements

- Python 3.14
- NumPy
- Numba

Install dependencies:

```bash
pip install -r requirements.txt
```

## Run

```bash
python model_run.py --help
```

Invented sample inputs are in `examples/sample_inputs.zip`. Unzip them, then point the program at the sample input folder and a new output folder.

Input formats are described in `FORMATS.md`.

## Outputs

The program writes design tables, chosen designs and robust design results as CSV files. Completed tables are kept on restart, so long runs can continue after a stop.

## Limits

This is research code. Results depend on flow data, demand, costs and site assumptions. Check against site survey and measured data before engineering use.

## Author

Oku Friday Etuk, mechanical engineer working on maintenance, reliability and renewable energy systems.

## Licence

MIT. See `LICENSE`.
