"""Convert the train/test split CSVs to compact parquet files in cache/.

Keeps only the columns the model uses. Times are stored as timestamps; station ids as strings.
"""
import pyarrow as pa
import pyarrow.csv as pv
import pyarrow.parquet as pq
from pathlib import Path

COLS = ["rideable_type", "started_at", "ended_at", "start_station_name", "start_station_id",
        "end_station_name", "end_station_id", "start_lat", "start_lng", "end_lat", "end_lng",
        "member_casual", "day_type"]
Path("cache").mkdir(exist_ok=True)
for split in ["test", "train"]:
    opts = pv.ConvertOptions(
        include_columns=COLS,
        column_types={"start_station_id": pa.string(), "end_station_id": pa.string(),
                      "started_at": pa.timestamp("ms"), "ended_at": pa.timestamp("ms")})
    t = pv.read_csv(f"data/splits/{split}.csv", convert_options=opts,
                    read_options=pv.ReadOptions(block_size=1 << 26))
    for c in ["rideable_type", "start_station_name", "end_station_name", "member_casual", "day_type",
              "start_station_id", "end_station_id"]:
        t = t.set_column(t.schema.get_field_index(c), c, t[c].dictionary_encode())
    pq.write_table(t, f"cache/{split}.parquet", compression="zstd")
    print(split, t.num_rows, flush=True)
