import sys
from pathlib import Path
import pandas as pd
import numpy as np

# Setup paths to import from src
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from peer import build_adjacency_graph

class Injector:
    def __init__(self, df: pd.DataFrame, locs: pd.DataFrame):
        self.df = df.copy()
        self.locs = locs
        self.adjacency, _ = build_adjacency_graph(self.locs)
        self.ground_truth = []
        
    def inject_scenarios(self, scenarios: list) -> pd.DataFrame:
        df_mod = self.df.copy()
        # Make timestamp proper datetime for filtering
        df_mod["timestamp"] = pd.to_datetime(df_mod["timestamp"])
        
        for scene in scenarios:
            sid = scene["station_id"]
            start_date = pd.to_datetime(scene["start_date"])
            duration = scene["duration_days"]
            target_dates = [start_date + pd.Timedelta(days=i) for i in range(duration)]
            
            ftype = scene["fault_type"]
            params = scene["params"]
            
            stations_to_modify = [sid]
            
            if ftype == "REGIONAL_EVENT":
                peers = self.adjacency.get(sid, [])
                stations_to_modify.extend(peers)
                
            for s in stations_to_modify:
                for target_date in target_dates:
                    # Find the exact row index
                    mask = (df_mod["station_id"] == s) & (df_mod["timestamp"].dt.date == target_date.date())
                    if not mask.any():
                        continue
                        
                    idx = df_mod[mask].index[0]
                    
                    if ftype == "TEMPERATURE_SPIKE" or ftype == "REGIONAL_EVENT":
                        df_mod.at[idx, "temperature_c"] += params["delta_c"]
                    elif ftype == "PRESSURE_JUMP":
                        df_mod.at[idx, "pressure_hpa"] += params["delta_hpa"]
                    elif ftype == "HUMIDITY_CORRUPTION":
                        df_mod.at[idx, "humidity_pct"] = params["value"]
                    elif ftype == "FROZEN_SENSOR":
                        # Get the value from the day before the start date
                        base_mask = (df_mod["station_id"] == s) & (df_mod["timestamp"].dt.date == (start_date - pd.Timedelta(days=1)).date())
                        if base_mask.any():
                            base_idx = df_mod[base_mask].index[0]
                            df_mod.at[idx, "temperature_c"] = df_mod.at[base_idx, "temperature_c"]
                            df_mod.at[idx, "pressure_hpa"] = df_mod.at[base_idx, "pressure_hpa"]
                            df_mod.at[idx, "humidity_pct"] = df_mod.at[base_idx, "humidity_pct"]
                    elif ftype == "GRADUAL_DRIFT":
                        day_offset = (target_date - start_date).days
                        drift = (day_offset + 1) * params["daily_delta_c"]
                        df_mod.at[idx, "temperature_c"] += drift
                    elif ftype == "COMMUNICATION_GAP":
                        # Set to NaN or drop row.
                        # The prompt says "Remove observations for consecutive dates"
                        df_mod.at[idx, "temperature_c"] = np.nan
                        df_mod.at[idx, "pressure_hpa"] = np.nan
                        df_mod.at[idx, "humidity_pct"] = np.nan
                        
            # Record ground truth (only for the target station, we measure metrics on the primary station)
            for target_date in target_dates:
                # We expect the anomaly to trigger on these dates
                self.ground_truth.append({
                    "case_id": scene["case_id"],
                    "station_id": sid,
                    "date": str(target_date.date()),
                    "fault_type": ftype,
                    "expected_root_cause": scene["expected_root_cause"]
                })
                
        # Drop rows where everything is NaN (simulating communication gap)
        df_mod = df_mod.dropna(subset=["temperature_c", "pressure_hpa", "humidity_pct"], how="all").reset_index(drop=True)
        
        # Convert timestamp back to string for pipeline compatibility
        df_mod["timestamp"] = df_mod["timestamp"].dt.strftime("%Y-%m-%d %H:%M:%S%z")
        
        return df_mod, self.ground_truth
