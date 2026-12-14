"""Generate a small synthetic input directory for the OD estimator."""
from pathlib import Path
import csv
from itertools import combinations

root = Path("example_input")
group = root / "pattern_inputs" / "P001"
group.mkdir(parents=True, exist_ok=True)


def write(path, columns, rows):
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(columns.split())
        writer.writerows(rows)


stops = "ABCD"
write(root / "pattern_model_manifest.csv",
      "pattern_id included_in_input_package eligible_runs_strict", [["P001", "Yes", 20]])
write(group / "stations.csv", "stop_position stop_name", enumerate(stops))
write(group / "allowed_od_cells.csv",
      "pattern_od_cell_index origin_position destination_position global_od_id origin_stop destination_stop",
      [(k, i, j, stops[i] + stops[j], stops[i], stops[j])
       for k, (i, j) in enumerate(combinations(range(4), 2))])
runs, counts = [], []
for k in range(20):
    run = f"R{k:02}"
    runs.append((run, k, 8 if k % 2 else 16))
    board = [10 + k % 3, 6, 2, 0]
    alight = [0, 2, 7, sum(board) - 9]
    counts.extend((run, i, board[i], alight[i]) for i in range(4))
write(group / "run_metadata.csv", "run_id pattern_trip_index departure_hour_decimal", runs)
write(group / "counts_long.csv", "run_id stop_position boarding alighting", counts)
