# Hydropower Hybrid Model

A Python model for sizing and testing small off grid hydro, solar PV, battery and diesel systems hour by hour.

The model compares designs made with coarse river flow inputs against performance on daily river flow. It reports yearly energy results, costs, chosen designs and a robust design.

## Requirements

- Python 3.14
- NumPy
- Numba

## Run

```bash
python model_run.py --help
```

Input folders must follow the formats used by the research project. Sample data are not included in this first public release.

## Author

Oku Friday Etuk, mechanical engineer working on maintenance, reliability and renewable energy systems.

## Status

Research code under active development. Results should be checked against site data before engineering use.
