from pathlib import Path
import math
import numpy as np
import pandas as pd

SCRIPT_DIR = Path(__file__).resolve().parent

PROJECT_DIR = SCRIPT_DIR

DATA_ROOT = (PROJECT_DIR
    / "ActivityRecognition"
    / "Data"
    / "PublicDataset"
    / "Geolife Trajectories 1.3"
    / "Data")
OUTPUT_DIR = PROJECT_DIR / "Outputs"
FINAL_OUTPUT = OUTPUT_DIR / "geolife_public_dataset_final.csv"
EXCLUDED_OUTPUT = OUTPUT_DIR / "geolife_excluded_windows.csv"

WINDOW_SECONDS = 60
WINDOW_STEP_SECONDS = 30
MIN_GPS_RECORDS = 10
MAX_GPS_GAP_SECONDS = 10
SUSPICIOUS_SPEED_MPS = 8.0
EXCLUDED_SPEED_MPS = 20.0
MIN_RETAINED_INTERVAL_RATIO = 0.50
EARTH_RADIUS_M = 6_371_000.0
ACTIVITY_MAP = {"walk": "walking",
    "walking": "walking",
    "run": "running",
    "running": "running",
    "bike": "cycling",
    "biking": "cycling",
    "cycling": "cycling",
    "cycle": "cycling",}
FEATURE_COLUMNS = ["mean_speed_mps","max_speed_mps","min_speed_mps","std_speed_mps",
    "mean_acceleration_mps2","max_acceleration_mps2","min_acceleration_mps2","std_acceleration_mps2",
    "total_distance_m","mean_bearing_degrees","mean_turning_magnitude_degrees","max_turning_magnitude_degrees",]
def haversine_distance(lat1, lon1, lat2, lon2):
    """Vectorized great-circle distance in metres."""
    lat1 = np.radians(np.asarray(lat1, dtype=float))
    lon1 = np.radians(np.asarray(lon1, dtype=float))
    lat2 = np.radians(np.asarray(lat2, dtype=float))
    lon2 = np.radians(np.asarray(lon2, dtype=float))
    dlat = lat2 - lat1
    dlon = lon2 - lon1
    a = (np.sin(dlat / 2.0) ** 2
        + np.cos(lat1) * np.cos(lat2) * np.sin(dlon / 2.0) ** 2)
    a = np.clip(a, 0.0, 1.0)
    return 2.0 * EARTH_RADIUS_M * np.arctan2(
        np.sqrt(a), np.sqrt(1.0 - a))
def calculate_bearing(lat1, lon1, lat2, lon2):
    """Initial bearing from point 1 to point 2, in degrees [0, 360)."""
    lat1 = np.radians(np.asarray(lat1, dtype=float))
    lon1 = np.radians(np.asarray(lon1, dtype=float))
    lat2 = np.radians(np.asarray(lat2, dtype=float))
    lon2 = np.radians(np.asarray(lon2, dtype=float))
    delta_lon = lon2 - lon1
    y = np.sin(delta_lon) * np.cos(lat2)
    x = (
        np.cos(lat1) * np.sin(lat2)
        - np.sin(lat1) * np.cos(lat2) * np.cos(delta_lon))
    return (np.degrees(np.arctan2(y, x)) + 360.0) % 360.0
def circular_mean_degrees(values):
    """Circular mean for angles, avoiding the 0/360-degree boundary issue."""
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    if len(values) == 0:
        return np.nan
    radians = np.radians(values)
    return (
        np.degrees(np.arctan2(np.mean(np.sin(radians)), np.mean(np.cos(radians)))) + 360.0) % 360.0
#parse the input
def read_user_labels(user_dir):
    """Read one user's labels.txt and return supported activity intervals."""
    labels_file = user_dir / "labels.txt"
    if not labels_file.exists():
        return []
    try:
        labels = pd.read_csv(
            labels_file,
            sep=r"\s+",
            header=None,
            names=["start_date", "start_clock", "end_date", "end_clock", "mode"],
            skiprows=1,
            engine="python",)
    except Exception:
        return []
    intervals = []
    for row in labels.itertuples(index=False):
        mode = str(row.mode).strip().lower()
        activity = ACTIVITY_MAP.get(mode)
        if activity is None:
            continue
        start = pd.to_datetime(
            f"{row.start_date} {row.start_clock}", errors="coerce")
        end = pd.to_datetime(
            f"{row.end_date} {row.end_clock}", errors="coerce")
        if pd.isna(start) or pd.isna(end) or end <= start:
            continue
        intervals.append({"activity_interval_id": len(intervals) + 1,
            "start_time": start,
            "end_time": end,
            "activity": activity,})
    return intervals
def read_plt_file(plt_file, user_id):
    """Read a GeoLife .plt trajectory file (six header rows)."""
    try:
        data = pd.read_csv(
            plt_file,
            skiprows=6,
            header=None,
            names=["latitude", "longitude", "unused", "altitude",
                "date_serial", "date", "time"
            ],)
    except Exception:
        return pd.DataFrame()
    if data.empty:
        return pd.DataFrame()
    data["latitude"] = pd.to_numeric(data["latitude"], errors="coerce")
    data["longitude"] = pd.to_numeric(data["longitude"], errors="coerce")
    data["timestamp"] = pd.to_datetime(
        data["date"].astype(str) + " " + data["time"].astype(str),
        errors="coerce",)

    data = data.dropna(subset=["latitude", "longitude", "timestamp"])
    data = data[
        data["latitude"].between(-90, 90)
        & data["longitude"].between(-180, 180)].copy()

    data["user_id"] = user_id
    data["trajectory_file"] = plt_file.name
    return data[["user_id", "trajectory_file", "timestamp", "latitude", "longitude"]]

def load_labelled_points():
    """Load GPS points that fall inside supported labelled intervals."""
    if not DATA_ROOT.exists():
        raise FileNotFoundError(
            f"GeoLife Data folder not found: {DATA_ROOT}\n"
            "Place the extracted 'Geolife Trajectories 1.3' folder beside this script.")
    labelled_groups = []
    for user_dir in sorted(p for p in DATA_ROOT.iterdir() if p.is_dir()):
        trajectory_dir = user_dir / "Trajectory"
        if not trajectory_dir.exists():
            continue
        intervals = read_user_labels(user_dir)
        if not intervals:
            continue
        user_id = user_dir.name
        for plt_file in sorted(trajectory_dir.glob("*.plt")):
            points = read_plt_file(plt_file, user_id)
            if points.empty:
                continue
            for interval in intervals:
                selected = points[
                    (points["timestamp"] >= interval["start_time"])
                    & (points["timestamp"] <= interval["end_time"])].copy()
                if selected.empty:
                    continue

                selected["activity_interval_id"] = interval["activity_interval_id"]
                selected["activity"] = interval["activity"]
                labelled_groups.append(selected)
    if not labelled_groups:
        raise RuntimeError(
            "No labelled walking, running or cycling GPS points were found. "
            "Check the GeoLife folder structure and labels.txt files.")

    return pd.concat(labelled_groups, ignore_index=True)
#cleaning and segmenting the GPS points into continuous segments based on gaps and duplicates.
def clean_and_segment(points):
    """
    Average duplicate timestamps and split each labelled trajectory
    wherever consecutive GPS timestamps are more than 10 seconds apart.
    """
    group_cols = ["user_id", "trajectory_file", "activity_interval_id", "activity"]
    cleaned_groups = []

    for key, group in points.groupby(group_cols, sort=False):
        group = (group.groupby("timestamp", as_index=False)
            .agg(latitude=("latitude", "mean"),
                 longitude=("longitude", "mean"))
            .sort_values("timestamp")
            .reset_index(drop=True))
        gaps = group["timestamp"].diff().dt.total_seconds()
        segment_starts = (gaps.isna() | (gaps > MAX_GPS_GAP_SECONDS)).cumsum()

        for segment_id, segment in group.groupby(segment_starts):
            if len(segment) < MIN_GPS_RECORDS:
                continue
            segment = segment.copy()
            segment["user_id"] = key[0]
            segment["trajectory_file"] = key[1]
            segment["activity_interval_id"] = key[2]
            segment["activity"] = key[3]
            segment["segment_id"] = int(segment_id)
            cleaned_groups.append(segment)
    if not cleaned_groups:
        raise RuntimeError("No continuous GPS segments remained after cleaning.")

    return cleaned_groups

def extract_window_features(window):
    """Calculate the project's 12 movement features and quality metadata."""
    window = (
        window.groupby("timestamp", as_index=False)
        .agg(latitude=("latitude", "mean"),
             longitude=("longitude", "mean"))
        .sort_values("timestamp")
        .reset_index(drop=True))

    if len(window) < MIN_GPS_RECORDS:
        return None, {"reason": "fewer_than_10_gps_records"}
    lat = window["latitude"].to_numpy(dtype=float)
    lon = window["longitude"].to_numpy(dtype=float)
    times = window["timestamp"]

    time_diff = times.diff().dt.total_seconds().to_numpy()[1:]
    distance = haversine_distance(
        lat[:-1], lon[:-1], lat[1:], lon[1:])
    positive_time = time_diff > 0
    speed = np.full(len(distance), np.nan, dtype=float)
    speed[positive_time] = distance[positive_time] / time_diff[positive_time]

    finite_speed = np.isfinite(speed)
    flagged = finite_speed & (speed > SUSPICIOUS_SPEED_MPS)
    excluded = finite_speed & (speed > EXCLUDED_SPEED_MPS)
    retained = finite_speed & (speed <= EXCLUDED_SPEED_MPS)

    total_intervals = len(speed)
    valid_intervals = int(retained.sum())
    retained_ratio = (valid_intervals / total_intervals if total_intervals else 0.0)
    quality = {
        "flagged_intervals": int(flagged.sum()),
        "excluded_intervals": int(excluded.sum()),
        "suspicious_intervals_retained": int((flagged & retained).sum()),
        "unique_timestamps": int(window["timestamp"].nunique()),
        "total_intervals": int(total_intervals),
        "valid_intervals": valid_intervals,
        "retained_interval_ratio": retained_ratio,}
    if retained_ratio < MIN_RETAINED_INTERVAL_RATIO:
        quality["reason"] = "less_than_50_percent_intervals_retained"
        return None, quality
    #apply the >20 m/s exclusion to movement calculations.
    speed_used = speed.copy()
    speed_used[~retained] = np.nan
    #Acceleration is measured between the midpoints of adjacent intervals.
    acceleration = np.full(max(len(speed_used) - 1, 0), np.nan)
    if len(speed_used) > 1:
        midpoint_spacing = (time_diff[:-1] + time_diff[1:]) / 2.0
        speed_change = np.diff(speed_used)
        valid_acc = ((midpoint_spacing > 0)
            & np.isfinite(speed_change)
            & np.isfinite(midpoint_spacing))
        acceleration[valid_acc] = (
            speed_change[valid_acc] / midpoint_spacing[valid_acc])
    #Bearings are calculated for each GPS interval; excluded intervals are
    #removed before direction summaries are calculated.
    bearings = calculate_bearing(
        lat[:-1], lon[:-1], lat[1:], lon[1:])
    bearings_used = bearings[retained]
    mean_bearing = circular_mean_degrees(bearings_used)

    if len(bearings_used) > 1:
        bearing_change = np.diff(bearings_used)
        turning = np.abs((bearing_change + 180.0) % 360.0 - 180.0)
    else:
        turning = np.array([], dtype=float)

    speed_values = speed_used[np.isfinite(speed_used)]
    acceleration_values = acceleration[np.isfinite(acceleration)]

    features = {"mean_speed_mps": float(np.mean(speed_values)) if len(speed_values) else np.nan,
        "max_speed_mps": float(np.max(speed_values)) if len(speed_values) else np.nan,
        "min_speed_mps": float(np.min(speed_values)) if len(speed_values) else np.nan,
        "std_speed_mps": float(np.std(speed_values, ddof=1)) if len(speed_values) >= 2 else np.nan,
        "mean_acceleration_mps2": float(np.mean(acceleration_values)) if len(acceleration_values) else np.nan,
        "max_acceleration_mps2": float(np.max(acceleration_values)) if len(acceleration_values) else np.nan,
        "min_acceleration_mps2": float(np.min(acceleration_values)) if len(acceleration_values) else np.nan,
        "std_acceleration_mps2": float(np.std(acceleration_values, ddof=1)) if len(acceleration_values) >= 2 else np.nan,
        "total_distance_m": float(np.sum(distance[retained])) if len(distance) else np.nan,
        "mean_bearing_degrees": float(mean_bearing),
        "mean_turning_magnitude_degrees": float(np.mean(turning)) if len(turning) else np.nan,
        "max_turning_magnitude_degrees": float(np.max(turning)) if len(turning) else np.nan,}

    if not np.isfinite(np.array(list(features.values()), dtype=float)).all():
        quality["reason"] = "missing_or_non_finite_feature"
        return None, quality
    return features, quality
def create_windows(segments):
    """Create 60-second windows with 30-second steps from each segment."""
    accepted = []
    excluded_rows = []
    window_id = 0
    for segment in segments:
        segment = segment.sort_values("timestamp").reset_index(drop=True)
        first_time = segment["timestamp"].iloc[0]
        last_time = segment["timestamp"].iloc[-1]
        start = first_time
        while start + pd.Timedelta(seconds=WINDOW_SECONDS) <= last_time:
            end = start + pd.Timedelta(seconds=WINDOW_SECONDS)
            window = segment[
                (segment["timestamp"] >= start)
                & (segment["timestamp"] <= end)].copy()
            if len(window) >= MIN_GPS_RECORDS:
                features, quality = extract_window_features(window)
                if features is not None:
                    window_id += 1
                    row = {"window_id": window_id,"user_id": segment["user_id"].iloc[0],
                        "trajectory_file": segment["trajectory_file"].iloc[0],
                        "activity_interval_id": int(segment["activity_interval_id"].iloc[0]),
                        "activity": segment["activity"].iloc[0],
                        "segment_id": int(segment["segment_id"].iloc[0]),
                        "start_time": start,
                        "end_time": end,
                        "gps_records": int(window["timestamp"].nunique()),}
                    row.update(features)
                    row.update(quality)
                    accepted.append(row)
                else:
                    excluded_rows.append({
                        "user_id": segment["user_id"].iloc[0],
                        "trajectory_file": segment["trajectory_file"].iloc[0],
                        "activity": segment["activity"].iloc[0],
                        "start_time": start,
                        "end_time": end,
                        "gps_records": int(window["timestamp"].nunique()),
                        **quality,})
            start += pd.Timedelta(seconds=WINDOW_STEP_SECONDS)
    return pd.DataFrame(accepted), pd.DataFrame(excluded_rows)

def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    print("Reading GeoLife trajectories and activity labels...")
    points = load_labelled_points()
    print("Cleaning duplicate timestamps and splitting GPS gaps...")
    segments = clean_and_segment(points)
    print("Creating windows and extracting movement features...")
    final_df, excluded_df = create_windows(segments)

    if final_df.empty:
        raise RuntimeError("No accepted windows were generated.")

    leading_columns = ["window_id", "user_id", "trajectory_file",
        "activity_interval_id", "activity", "segment_id",
        "start_time", "end_time", "gps_records",]
    quality_columns = ["flagged_intervals", "excluded_intervals",
        "suspicious_intervals_retained", "unique_timestamps",
        "total_intervals", "valid_intervals", "retained_interval_ratio",]
    final_df = final_df[leading_columns + FEATURE_COLUMNS + quality_columns]

    final_df.to_csv(FINAL_OUTPUT, index=False)
    excluded_df.to_csv(EXCLUDED_OUTPUT, index=False)

    print(f"\nSaved: {FINAL_OUTPUT}")
    print(f"Accepted windows: {len(final_df):,}")
    print("Windows per activity:")
    print(final_df["activity"].value_counts().to_string())
    print(f"Excluded windows saved: {len(excluded_df):,}")

if __name__ == "__main__":
    main()
