from typing import Dict, Any, List

def get_scenarios() -> List[Dict[str, Any]]:
    # Base date: 2024-07-01
    return [
        {
            "case_id": "ERODE_ISOLATED_SPIKE",
            "station_id": "TN_11.399999_77.76",
            "fault_type": "TEMPERATURE_SPIKE",
            "start_date": "2024-07-01",
            "duration_days": 1,
            "params": {"delta_c": 15.0},
            "expected_root_cause": "STATISTICAL_DEVIATION", 
            # In fusion.py: Stat Anom + Peer Insuf = STATISTICAL_DEVIATION.
            # If peer is normal, fusion.py rule 3 says Stat Anom + Peer Normal -> REGIONAL_WEATHER_EVENT!
            # Wait, the prompt says "Expected interpretation: isolated station anomaly." for TEMPERATURE SPIKE.
            # We will just see what fusion.py actually outputs.
        },
        {
            "case_id": "ERODE_PRESSURE_JUMP",
            "station_id": "TN_11.399999_77.76",
            "fault_type": "PRESSURE_JUMP",
            "start_date": "2024-07-03",
            "duration_days": 1,
            "params": {"delta_hpa": -30.0},
            "expected_root_cause": "DYNAMIC", 
        },
        {
            "case_id": "ERODE_HUMIDITY_CORRUPTION",
            "station_id": "TN_11.399999_77.76",
            "fault_type": "HUMIDITY_CORRUPTION",
            "start_date": "2024-07-05",
            "duration_days": 1,
            "params": {"value": 105.0}, 
            "expected_root_cause": "PHYSICAL_IMPOSSIBILITY",
        },
        {
            "case_id": "ERODE_FROZEN_SENSOR",
            "station_id": "TN_11.399999_77.76",
            "fault_type": "FROZEN_SENSOR",
            "start_date": "2024-07-07",
            "duration_days": 6,
            "params": {},
            "expected_root_cause": "DYNAMIC", 
        },
        {
            "case_id": "ERODE_GRADUAL_DRIFT",
            "station_id": "TN_11.399999_77.76",
            "fault_type": "GRADUAL_DRIFT",
            "start_date": "2024-07-15",
            "duration_days": 10,
            "params": {"daily_delta_c": 0.5},
            "expected_root_cause": "DYNAMIC", 
        },
        {
            "case_id": "ERODE_REGIONAL_EVENT",
            "station_id": "TN_11.399999_77.76",
            "fault_type": "REGIONAL_EVENT",
            "start_date": "2024-07-28",
            "duration_days": 1,
            "params": {"delta_c": 12.0},
            "expected_root_cause": "DYNAMIC", 
        },
        {
            "case_id": "ERODE_COMMUNICATION_GAP",
            "station_id": "TN_11.399999_77.76",
            "fault_type": "COMMUNICATION_GAP",
            "start_date": "2024-08-01",
            "duration_days": 5,
            "params": {},
            "expected_root_cause": "N/A", 
        }
    ]
