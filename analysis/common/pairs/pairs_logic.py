import numpy as np
import pandas as pd

def find_pairs(ecg_peaks, ppg_peaks, expected_pat=250, window=150):
    results = []
    ppg_used = np.zeros(len(ppg_peaks), dtype=bool)
    
    for r_peak in ecg_peaks:
        expected_ppg_time = r_peak + expected_pat
        distances = np.abs(ppg_peaks - expected_ppg_time)
        closest_idx = np.argmin(distances)
        
        if distances[closest_idx] <= window and not ppg_used[closest_idx]:
            results.append({
                'r_peak': r_peak, 
                'ppg_peak': ppg_peaks[closest_idx], 
                'status': 'pair'
            })
            ppg_used[closest_idx] = True
        else:
            results.append({
                'r_peak': r_peak, 
                'ppg_peak': np.nan, 
                'status': 'miss'
            })
            
    for i, ppg_peak in enumerate(ppg_peaks):
        if not ppg_used[i]:
            results.append({
                'r_peak': np.nan, 
                'ppg_peak': ppg_peak, 
                'status': 'extra'
            })
            
    return pd.DataFrame(results)