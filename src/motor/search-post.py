# I need a post-processor for design search data.
# Performance of design is fundamentally a N-dimension input and M-dimension output function.
# I want to see the sensitivity of all performance metrics to one input.
# That is, I want to see the sensitivity of all M outputs to some input i.
# The input to this program is a CSV with the first columns containing the N inputs, and the remaining being the M outputs.
# I want M plots of the jth output over the ith input.

# read csv, store each row as array of a 3-element tuple. with the first element being the full row
# find the value for the target column. store this in the second element
# find the slice that contains parameter columns (use parameter object names)
# create a set-mapping for these slices. that is, make a unique id for each unique slice. if the slice has been seen, use the stored ID mapping. store this in the thrid element.
# let K be the size of the set. create a 2d array "data" of length K. data[i] will contain all rows where ID=i
# for each RESULT_FIELD, make 1 figure with K lines of that column over the target column for each array in "data".
# each line should be labeled with their set ID.
# print out a mapping of set ID to parameters on the console.

import argparse
import csv
from pathlib import Path

import matplotlib.pyplot as plt

from .sim import *

# These are the output fields written by search.py. Input fields are discovered from the CSV
# header, so this also works if the search varies a different set of Parameters.
PARAMETER_FIELDS = [
    "D",
    "N",
    "t_nd",
    "t_coil",
    "R",
    "cored"
]

RESULT_FIELDS = [
    # "axial_load_maxwell",
    "axial_load_bn",
    # "L_ph",
    "B_g",
    "holding_torque",
    "rpm_noload",
    # "rpm_corner",
    # "peak_power_uncapped",
]


def read_search_csv(csv_path):
    """Read rows as (full row, target value, slice ID) tuples."""
    with csv_path.open(newline="", encoding="utf-8-sig") as file:
        reader = csv.DictReader(file)
        if not reader.fieldnames:
            raise ValueError(f"CSV has no header: {csv_path}")

        fieldnames = reader.fieldnames
        result_fields = [name for name in RESULT_FIELDS if name in fieldnames]
        if not result_fields:
            raise ValueError("CSV does not contain any recognized result fields")

        # search.py writes all parameter columns before the result columns.
        first_result_index = min(fieldnames.index(name) for name in result_fields)
        parameter_fields = [name for name in PARAMETER_FIELDS if name in fieldnames]
        if not parameter_fields:
            raise ValueError("CSV does not contain parameter columns before its results")

        rows = list(reader)

    return fieldnames, parameter_fields, result_fields, rows


def numeric_value(row, field):
    """Convert a CSV value to a number, with a useful error on invalid data."""
    try:
        return float(row[field])
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Column {field!r} must contain numeric values; got {row[field]!r}") from exc


parser = argparse.ArgumentParser(
    description="Plot each design-search result against one input parameter."
)
parser.add_argument("csv_file", type=Path, help="CSV file produced by search.py")
parser.add_argument(
    "--target",
    help="input parameter for the x-axis (default: first non-boolean parameter, or first parameter)",
)
args = parser.parse_args()

fieldnames, parameter_fields, result_fields, rows = read_search_csv(args.csv_file)
if not rows:
    raise ValueError(f"CSV contains no data rows: {args.csv_file}")

target_field = args.target
if target_field is None:
    target_field = next(
        (name for name in parameter_fields if rows[0][name].strip().lower() not in {"true", "false"}),
        parameter_fields[0],
    )
if target_field not in parameter_fields:
    raise ValueError(
        f"Target {target_field!r} is not a parameter column. Available parameters: "
        + ", ".join(parameter_fields)
    )

slice_fields = [name for name in parameter_fields if name != target_field]
set_ids = {}
set_parameters = []
data = []
processed_rows = []

for row in rows:
    parameter_values = tuple(row[name] for name in slice_fields)
    if parameter_values not in set_ids:
        set_id = len(set_ids)
        set_ids[parameter_values] = set_id
        set_parameters.append(dict(zip(slice_fields, parameter_values)))
        data.append([])
    set_id = set_ids[parameter_values]
    row_tuple = (row, numeric_value(row, target_field), set_id)
    processed_rows.append(row_tuple)
    data[set_id].append(row_tuple)

print(f"Target parameter: {target_field}")
print("Set ID to parameter mapping:")
for set_id, parameters in enumerate(set_parameters):
    print(f"  {set_id}: {parameters if parameters else '(no other parameters)'}")

plots_per_figure = 4
for start in range(0, len(result_fields), plots_per_figure):
    figure_fields = result_fields[start : start + plots_per_figure]
    figure, axes = plt.subplots(2, 2, figsize=(12, 9), squeeze=False)
    axes = axes.flatten()

    for axis, result_field in zip(axes, figure_fields):
        for set_id, group in enumerate(data):
            ordered = sorted(group, key=lambda item: item[1])
            x_values = [target_value for _, target_value, _ in ordered]
            y_values = [numeric_value(row, result_field) for row, _, _ in ordered]
            axis.plot(x_values, y_values, marker="o", label=f"Set {set_id}")

        axis.set_xlabel(target_field)
        axis.set_ylabel(result_field)
        axis.set_title(f"{result_field} vs {target_field}")
        axis.grid(True, alpha=0.3)
        if data:
            axis.legend(title="Set ID")

    for axis in axes[len(figure_fields) :]:
        axis.set_visible(False)

    figure.tight_layout()


plt.show()

