"""
EEG Analysis Script for Muse Data
Computes Power Spectral Density (PSD) and Theta/Beta Ratio (TBR)
using Welch's method via SciPy.

Usage:
    python eeg_analysis.py <folder_name>
    
Output:
    <folder_name>_output/
        plots/              PSD curves, TBR comparison, band power distributions
        psd_data/           Raw PSD values per session (CSV)
        tbr_results.csv     Summary metrics per session
        bandpower_summary.csv   Band powers per channel
        diagnostic_report.txt   Analysis of power variation
        diagnostic_data.csv     Raw diagnostic metrics
"""

import sys
import glob
import re
import numpy as np
import pandas as pd
from scipy import signal
from scipy.integrate import simpson
from pathlib import Path
import matplotlib.pyplot as plt


# =============================================================================
# CONSTANTS
# =============================================================================

SAMPLE_RATE = 256  # Muse S samples at 256 Hz

# Frequency bands (Hz) - matching State-of-Float paper
BANDS = {
    'delta': (0.5, 4),
    'theta': (4, 7),
    'alpha': (8, 12),
    'beta': (13, 30),
    'gamma': (30, 50)
}

# EEG channel names
RAW_CHANNELS = ['TP9_RAW', 'AF7_RAW', 'AF8_RAW', 'TP10_RAW']
CHANNEL_NAMES = ['TP9', 'AF7', 'AF8', 'TP10']


# =============================================================================
# FILENAME PARSING
# =============================================================================

def extract_session_label(filename):
    """
    Extract a clean label from Muse session filename.
    
    Input format: Muse_session_{timestamp}_{code}_Muse#.csv
    Output: Muse#
    
    Examples:
        'Muse_session_20260117_165810_ABC123_Muse4.csv' -> 'Muse4'
        'muse_session_20260117_165810_Muse1.csv' -> 'Muse1'
    """
    # Remove .csv extension
    name = filename.replace('.csv', '')
    
    # Try to find 'Muse' followed by a number at the end
    match = re.search(r'(Muse\d+)\s*$', name, re.IGNORECASE)
    if match:
        return match.group(1)
    
    # Fallback: take everything after the last underscore
    parts = name.split('_')
    if parts:
        return parts[-1]
    
    return name


# =============================================================================
# DATA LOADING
# =============================================================================

def load_muse_file(filepath):
    """
    Load a single Muse CSV file.
    
    Parameters
    ----------
    filepath : str or Path
        Path to the CSV file
        
    Returns
    -------
    pd.DataFrame
        Loaded and filtered dataframe (EEG packets only)
    """
    df = pd.read_csv(filepath)
    
    # Keep only EEG packet types
    df = df[df['PACKET_TYPE'] == 'EEG'].copy()
    
    # Reset index for clean sequential access
    df = df.reset_index(drop=True)
    
    return df


def load_all_sessions(data_dir='data', pattern='*.[Cc][Ss][Vv]'):
    """
    Load all Muse session files from a directory.
    
    Parameters
    ----------
    data_dir : str
        Directory containing the CSV files
    pattern : str
        Glob pattern to match files
        
    Returns
    -------
    dict
        Dictionary mapping clean label -> DataFrame
    """
    data_path = Path(data_dir)
    
    # Match various patterns
    files = list(data_path.glob('Muse_session_*.csv'))
    files += list(data_path.glob('muse_session_*.csv'))
    files += list(data_path.glob('Muse_session_*.CSV'))
    files = sorted(set(files))  # Remove duplicates, sort
    
    if not files:
        # Try any CSV file
        files = sorted(data_path.glob('*.csv'))
    
    if not files:
        raise FileNotFoundError(
            f"No CSV files found in '{data_dir}'"
        )
    
    sessions = {}
    for filepath in files:
        label = extract_session_label(filepath.name)
        print(f"Loading: {filepath.name} -> '{label}'")
        sessions[label] = load_muse_file(filepath)
        # Store original filename for reference
        sessions[label].attrs['original_filename'] = filepath.name
    
    print(f"\nLoaded {len(sessions)} session(s)")
    return sessions


# =============================================================================
# PREPROCESSING
# =============================================================================

def filter_by_quality(df, max_hsi=2, require_artifact_free=True):
    """
    Filter data to keep only high-quality samples.
    
    Parameters
    ----------
    df : pd.DataFrame
        Raw Muse dataframe
    max_hsi : int
        Maximum HSI (headband signal quality) value. 1=good, 2=ok, 4=bad
    require_artifact_free : bool
        If True, only keep samples where IS_GOOD=1 for all channels
        
    Returns
    -------
    pd.DataFrame
        Filtered dataframe with only clean samples
    """
    mask = pd.Series(True, index=df.index)
    
    # HSI (connection strength) filter
    hsi_cols = [
        'TP9_CONNECTION_STRENGTH(HSI)',
        'AF7_CONNECTION_STRENGTH(HSI)',
        'AF8_CONNECTION_STRENGTH(HSI)',
        'TP10_CONNECTION_STRENGTH(HSI)'
    ]
    
    for col in hsi_cols:
        if col in df.columns:
            mask &= df[col] <= max_hsi
    
    # Artifact filter
    if require_artifact_free:
        artifact_cols = [
            'TP9_ARTIFACT_FREE(IS_GOOD)',
            'AF7_ARTIFACT_FREE(IS_GOOD)',
            'AF8_ARTIFACT_FREE(IS_GOOD)',
            'TP10_ARTIFACT_FREE(IS_GOOD)'
        ]
        for col in artifact_cols:
            if col in df.columns:
                mask &= df[col] == 1
    
    return df[mask].copy()


def apply_bandpass_filter(data, lowcut=0.1, highcut=30, fs=SAMPLE_RATE, order=4):
    """
    Apply a Butterworth bandpass filter to the signal.
    """
    nyq = 0.5 * fs
    low = lowcut / nyq
    high = highcut / nyq
    
    # Clip to valid range
    low = max(low, 0.001)
    high = min(high, 0.999)
    
    b, a = signal.butter(order, [low, high], btype='band')
    
    # Use filtfilt for zero phase distortion
    filtered = signal.filtfilt(b, a, data)
    return filtered


def apply_notch_filter(data, freq=60.0, Q=30, fs=SAMPLE_RATE):
    """
    Apply a notch filter to remove power line interference.
    
    Parameters
    ----------
    freq : float
        Frequency to remove (60 Hz for North America, 50 Hz for Europe)
    Q : float
        Quality factor (higher = narrower notch)
    """
    b, a = signal.iirnotch(freq, Q, fs)
    return signal.filtfilt(b, a, data)


# =============================================================================
# PSD COMPUTATION
# =============================================================================

def compute_psd_welch(raw_signal, fs=SAMPLE_RATE, nperseg=256, noverlap=128):
    """
    Compute Power Spectral Density using Welch's method.
    
    Parameters
    ----------
    raw_signal : array-like
        Raw EEG signal in microvolts
    fs : int
        Sampling frequency (Muse S = 256 Hz)
    nperseg : int
        Length of each segment (1 second = 256 samples)
    noverlap : int
        Number of overlapping samples (50% = 128)
        
    Returns
    -------
    freqs : array
        Frequency bins
    psd : array
        Power spectral density (µV²/Hz)
    """
    freqs, psd = signal.welch(
        raw_signal,
        fs=fs,
        window='hann',
        nperseg=nperseg,
        noverlap=noverlap,
        scaling='density',
        detrend='constant'
    )
    return freqs, psd


def compute_bandpower(freqs, psd, band):
    """
    Compute absolute band power by integrating PSD over frequency band.
    
    Parameters
    ----------
    freqs : array
        Frequency bins from Welch's method
    psd : array
        Power spectral density values
    band : tuple
        (low_freq, high_freq) defining the band
        
    Returns
    -------
    float
        Absolute band power (µV²)
    """
    low, high = band
    
    # Find indices within band
    idx = np.logical_and(freqs >= low, freqs <= high)
    
    if not np.any(idx):
        return 0.0
    
    # Integrate PSD over the band using Simpson's rule
    band_power = simpson(psd[idx], x=freqs[idx])
    
    return band_power


def compute_all_bandpowers(freqs, psd):
    """
    Compute absolute and relative power for all standard frequency bands.
    
    Returns
    -------
    dict
        Contains 'absolute' and 'relative' sub-dicts, each mapping band name -> power value
    """
    absolute = {}
    for band_name, band_range in BANDS.items():
        absolute[band_name] = compute_bandpower(freqs, psd, band_range)
    
    # Total power across all bands
    total_power = sum(absolute.values())
    
    # Relative power (fraction of total)
    relative = {}
    for band_name, power in absolute.items():
        if total_power > 0:
            relative[band_name] = power / total_power
        else:
            relative[band_name] = np.nan
    
    return {
        'absolute': absolute,
        'relative': relative,
        'total': total_power
    }


# =============================================================================
# SESSION ANALYSIS
# =============================================================================

def analyze_session(df, session_name="unnamed", skip_quality_filter=False):
    """
    Run full PSD and TBR analysis on a single session.
    
    Parameters
    ----------
    df : pd.DataFrame
        Muse session dataframe
    session_name : str
        Label for this session
    skip_quality_filter : bool
        If True, skip quality filtering (use when HSI/artifact data is bad)
        
    Returns
    -------
    dict
        Analysis results including PSD and TBR for all channels
    """
    print(f"\nAnalyzing: {session_name}")
    print(f"  Total samples: {len(df)}")
    
    # Filter by quality (or skip if data has no good quality markers)
    if skip_quality_filter:
        print("  Quality filter: SKIPPED (using all data)")
        df_clean = df.copy()
    else:
        df_clean = filter_by_quality(df)
        pct = 100 * len(df_clean) / len(df) if len(df) > 0 else 0
        print(f"  Quality filter: kept {len(df_clean)}/{len(df)} samples ({pct:.1f}%)")
    
    if len(df_clean) < SAMPLE_RATE:  # Less than 1 second
        print("  ERROR: Insufficient clean data for analysis")
        return None
    
    # Compute duration
    duration_sec = len(df_clean) / SAMPLE_RATE
    
    # Analyze each channel
    channel_results = {}
    tbr_values = []
    
    for raw_col, ch_name in zip(RAW_CHANNELS, CHANNEL_NAMES):
        if raw_col not in df_clean.columns:
            print(f"  {raw_col} not found in data, skipping")
            continue
        
        # Get raw signal
        raw_signal = df_clean[raw_col].values
        
        # Remove NaN values
        raw_signal = raw_signal[~np.isnan(raw_signal)]
        
        if len(raw_signal) < SAMPLE_RATE:
            continue
        
        # Apply notch filter (60 Hz power line removal), then bandpass
        filtered_signal = apply_notch_filter(raw_signal)
        filtered_signal = apply_bandpass_filter(filtered_signal)
        
        # Compute PSD
        freqs, psd = compute_psd_welch(filtered_signal)
        
        # Compute band powers (absolute and relative)
        bandpowers = compute_all_bandpowers(freqs, psd)
        
        # Compute TBR
        theta_power = bandpowers['absolute']['theta']
        beta_power = bandpowers['absolute']['beta']
        
        if beta_power > 0:
            tbr = theta_power / beta_power
        else:
            tbr = np.nan
        
        channel_results[ch_name] = {
            'freqs': freqs,
            'psd': psd,
            'bandpowers': bandpowers,
            'tbr': tbr,
            'raw_signal_stats': {
                'mean': np.mean(raw_signal),
                'std': np.std(raw_signal),
                'min': np.min(raw_signal),
                'max': np.max(raw_signal),
                'range': np.max(raw_signal) - np.min(raw_signal)
            }
        }
        
        tbr_values.append(tbr)
        
        print(f"  {ch_name}: TBR={tbr:.3f}, θ={theta_power:.3f}, β={beta_power:.3f}")
    
    # Compute summary statistics
    tbr_values = [t for t in tbr_values if not np.isnan(t)]
    
    if tbr_values:
        tbr_median = np.median(tbr_values)
        tbr_mean = np.mean(tbr_values)
        tbr_std = np.std(tbr_values)
    else:
        tbr_median = tbr_mean = tbr_std = np.nan
    
    print(f"  --> Median TBR: {tbr_median:.3f}")
    
    return {
        'session': session_name,
        'duration_sec': duration_sec,
        'n_samples': len(df_clean),
        'channels': channel_results,
        'tbr_median': tbr_median,
        'tbr_mean': tbr_mean,
        'tbr_std': tbr_std
    }


def analyze_all_sessions(sessions, skip_quality_filter=False):
    """
    Analyze all loaded sessions.
    
    Parameters
    ----------
    sessions : dict
        Dictionary mapping session name -> DataFrame
    skip_quality_filter : bool
        If True, skip quality filtering
        
    Returns
    -------
    dict
        Dictionary mapping session name -> analysis results
    """
    results = {}
    
    for name, df in sessions.items():
        result = analyze_session(df, name, skip_quality_filter)
        if result is not None:
            results[name] = result
    
    return results


# =============================================================================
# DIAGNOSTIC ANALYSIS - WHY SOME BAND POWERS ARE MUCH LARGER
# =============================================================================

def generate_diagnostic_report(results, output_dir):
    """
    Generate a diagnostic report analyzing why band powers may differ dramatically.
    
    This examines:
    1. Raw signal amplitude differences
    2. Artifact contamination
    3. Signal quality metrics
    4. Outlier detection in power values
    """
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    report_lines = []
    report_lines.append("=" * 70)
    report_lines.append("DIAGNOSTIC REPORT: BAND POWER VARIATION ANALYSIS")
    report_lines.append("=" * 70)
    report_lines.append("")
    
    # Collect all band power data
    all_data = []
    
    for session_name, res in results.items():
        for ch_name, ch_data in res['channels'].items():
            bp = ch_data['bandpowers']
            stats = ch_data['raw_signal_stats']
            
            row = {
                'session': session_name,
                'channel': ch_name,
                'total_power': bp['total'],
                'raw_mean': stats['mean'],
                'raw_std': stats['std'],
                'raw_range': stats['range'],
                'raw_min': stats['min'],
                'raw_max': stats['max'],
            }
            
            # Add each band's absolute power
            for band_name in BANDS.keys():
                row[f'{band_name}_abs'] = bp['absolute'][band_name]
                row[f'{band_name}_rel'] = bp['relative'][band_name]
            
            all_data.append(row)
    
    df_diag = pd.DataFrame(all_data)
    
    # 1. Total power comparison
    report_lines.append("1. TOTAL POWER BY SESSION/CHANNEL (uV^2)")
    report_lines.append("-" * 50)
    
    power_summary = df_diag.pivot_table(
        index='session', 
        columns='channel', 
        values='total_power'
    )
    report_lines.append(power_summary.to_string())
    report_lines.append("")
    
    # Find min/max ratio
    powers = df_diag['total_power'].values
    max_power = np.max(powers)
    min_power = np.min(powers)
    if min_power > 0:
        power_ratio = max_power / min_power
        report_lines.append(f"Max/Min power ratio: {power_ratio:.1f}x")
        
        if power_ratio > 10:
            report_lines.append("Large variation in total power (>10x) detected.")
    
    report_lines.append("")
    
    # 2. Delta dominance check (artifact indicator)
    report_lines.append("2. DELTA/TOTAL RATIO")
    report_lines.append("-" * 50)
    
    df_diag['delta_ratio'] = df_diag['delta_rel']
    delta_pivot = df_diag.pivot_table(index='session', columns='channel', values='delta_ratio')
    report_lines.append(delta_pivot.to_string())
    report_lines.append("")
    
    high_delta = df_diag[df_diag['delta_ratio'] > 0.6]
    if len(high_delta) > 0:
        report_lines.append("Channels with delta ratio >60%:")
        for _, row in high_delta.iterrows():
            report_lines.append(f"  {row['session']} / {row['channel']}: {row['delta_ratio']*100:.1f}%")
    
    report_lines.append("")
    
    # 3. Correlation analysis
    report_lines.append("3. SIGNAL AMPLITUDE vs TOTAL POWER CORRELATION")
    report_lines.append("-" * 50)
    
    corr_std = np.corrcoef(df_diag['raw_std'], df_diag['total_power'])[0, 1]
    corr_range = np.corrcoef(df_diag['raw_range'], df_diag['total_power'])[0, 1]
    
    report_lines.append(f"r(signal_std, total_power):   {corr_std:.3f}")
    report_lines.append(f"r(signal_range, total_power): {corr_range:.3f}")
    
    report_lines.append("")
    report_lines.append("=" * 70)
    
    # Save report
    report_text = "\n".join(report_lines)
    report_path = output_path / "diagnostic_report.txt"
    
    with open(report_path, 'w') as f:
        f.write(report_text)
    
    # Also save the diagnostic dataframe
    df_diag.to_csv(output_path / "diagnostic_data.csv", index=False)
    
    return df_diag


def plot_diagnostic_comparison(results, output_dir):
    """
    Create diagnostic plots to visualize band power differences.
    """
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    # Collect data
    sessions = []
    channels = []
    total_powers = []
    raw_stds = []
    delta_ratios = []
    
    for session_name, res in results.items():
        for ch_name, ch_data in res['channels'].items():
            sessions.append(session_name)
            channels.append(ch_name)
            total_powers.append(ch_data['bandpowers']['total'])
            raw_stds.append(ch_data['raw_signal_stats']['std'])
            delta_ratios.append(ch_data['bandpowers']['relative']['delta'])
    
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    
    # 1. Total power by session
    ax = axes[0, 0]
    df_plot = pd.DataFrame({'session': sessions, 'channel': channels, 'total_power': total_powers})
    df_pivot = df_plot.pivot(index='channel', columns='session', values='total_power')
    df_pivot.plot(kind='bar', ax=ax)
    ax.set_ylabel('Total Power (µV²)')
    ax.set_title('Total Power by Session and Channel')
    ax.legend(title='Session', bbox_to_anchor=(1.02, 1))
    ax.set_xticklabels(ax.get_xticklabels(), rotation=0)
    
    # 2. Raw signal std by session
    ax = axes[0, 1]
    df_plot = pd.DataFrame({'session': sessions, 'channel': channels, 'raw_std': raw_stds})
    df_pivot = df_plot.pivot(index='channel', columns='session', values='raw_std')
    df_pivot.plot(kind='bar', ax=ax)
    ax.set_ylabel('Raw Signal Std Dev (µV)')
    ax.set_title('Signal Variability by Session and Channel')
    ax.legend(title='Session', bbox_to_anchor=(1.02, 1))
    ax.set_xticklabels(ax.get_xticklabels(), rotation=0)
    
    # 3. Scatter: raw std vs total power
    ax = axes[1, 0]
    colors = plt.cm.tab10(np.linspace(0, 1, len(set(sessions))))
    session_colors = {s: colors[i] for i, s in enumerate(sorted(set(sessions)))}
    
    for s, c, tp, rs in zip(sessions, channels, total_powers, raw_stds):
        ax.scatter(rs, tp, c=[session_colors[s]], label=s, s=100, alpha=0.7)
        ax.annotate(c, (rs, tp), fontsize=8, alpha=0.7)
    
    # Remove duplicate legend entries
    handles, labels = ax.get_legend_handles_labels()
    by_label = dict(zip(labels, handles))
    ax.legend(by_label.values(), by_label.keys(), title='Session')
    
    ax.set_xlabel('Raw Signal Std Dev (µV)')
    ax.set_ylabel('Total Power (µV²)')
    ax.set_title('Signal Variability vs Total Power')
    
    # 4. Delta ratio (artifact indicator)
    ax = axes[1, 1]
    df_plot = pd.DataFrame({'session': sessions, 'channel': channels, 'delta_ratio': delta_ratios})
    df_pivot = df_plot.pivot(index='channel', columns='session', values='delta_ratio')
    df_pivot.plot(kind='bar', ax=ax)
    ax.axhline(y=0.6, color='red', linestyle='--', label='Artifact threshold (60%)')
    ax.set_ylabel('Delta / Total Power Ratio')
    ax.set_title('Delta Dominance (High = Possible Artifacts)')
    ax.legend(title='Session', bbox_to_anchor=(1.02, 1))
    ax.set_xticklabels(ax.get_xticklabels(), rotation=0)
    
    plt.tight_layout()
    
    filepath = output_path / 'diagnostic_comparison.png'
    plt.savefig(filepath, dpi=150, bbox_inches='tight')
    plt.close()


# =============================================================================
# VISUALIZATION
# =============================================================================

def plot_psd_combined(results, output_dir='plots'):
    """
    Plot PSD curves for all sessions overlaid on a single chart per channel.
    """
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    
    # Updated bands to eliminate gaps
    plot_bands = {
        'delta': (0, 4),
        'theta': (4, 7.5),
        'alpha': (7.5, 12.5),
        'beta': (12.5, 30),
        'gamma': (30, 50)
    }
    
    band_colors = {
        'delta': ('gray', 0.15),
        'theta': ('blue', 0.15),
        'alpha': ('green', 0.15),
        'beta': ('red', 0.15),
        'gamma': ('purple', 0.15)
    }
    
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    axes = axes.flatten()
    
    session_names = list(results.keys())
    colors = plt.cm.tab10(np.linspace(0, 1, len(session_names)))
    
    # Find global min/max for consistent y-axis
    all_psd_db = []
    for res in results.values():
        for ch_name in CHANNEL_NAMES:
            if ch_name in res['channels']:
                psd = res['channels'][ch_name]['psd']
                psd_db = 10 * np.log10(psd + 1e-20)
                all_psd_db.extend(psd_db)
    
    y_min = np.floor(np.min(all_psd_db) / 10) * 10
    y_max = np.ceil(np.max(all_psd_db) / 10) * 10
    
    for idx, ch_name in enumerate(CHANNEL_NAMES):
        ax = axes[idx]
        
        # Shade frequency bands
        for band_name, (low, high) in plot_bands.items():
            color, alpha = band_colors[band_name]
            ax.axvspan(low, high, alpha=alpha, color=color)
        
        for i, (session_name, res) in enumerate(results.items()):
            if ch_name not in res['channels']:
                continue
            
            ch_data = res['channels'][ch_name]
            freqs = ch_data['freqs']
            psd = ch_data['psd']
            psd_db = 10 * np.log10(psd + 1e-20)
            
            ax.plot(freqs, psd_db, color=colors[i], linewidth=1.2, 
                    label=f"{session_name} (TBR={ch_data['tbr']:.2f})")
        
        ax.axhline(y=0, color='gray', linestyle='--', alpha=0.5)
        ax.set_xlabel('Frequency (Hz)')
        ax.set_ylabel('PSD (dB uV^2/Hz)')
        ax.set_title(ch_name)
        ax.set_xlim([0, 50])
        ax.set_ylim([y_min, y_max])
        ax.grid(True, alpha=0.3)
        ax.legend(loc='upper right', fontsize=7)
    
    # Add band legend
    band_legend_handles = [
        plt.Rectangle((0, 0), 1, 1, fc=band_colors[b][0], alpha=0.4, label=b.capitalize())
        for b in plot_bands.keys()
    ]
    fig.legend(handles=band_legend_handles, loc='lower center', ncol=5, 
               fontsize=9, frameon=True, title='Frequency Bands')
    
    plt.suptitle('Power Spectral Density Comparison', fontsize=12)
    plt.tight_layout()
    plt.subplots_adjust(bottom=0.12)
    
    filepath = Path(output_dir) / 'psd_combined.png'
    plt.savefig(filepath, dpi=150)
    plt.close()


def plot_psd_by_session(results, output_dir='plots'):
    """
    Plot PSD curves for all channels overlaid, one graph per session.
    """
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    
    # Updated bands to eliminate gaps
    plot_bands = {
        'delta': (0, 4),
        'theta': (4, 7.5),
        'alpha': (7.5, 12.5),
        'beta': (12.5, 30),
        'gamma': (30, 50)
    }
    
    band_colors_fill = {
        'delta': ('gray', 0.15),
        'theta': ('blue', 0.15),
        'alpha': ('green', 0.15),
        'beta': ('red', 0.15),
        'gamma': ('purple', 0.15)
    }
    
    channel_colors = {
        'TP9': 'tab:blue',
        'AF7': 'tab:orange',
        'AF8': 'tab:green',
        'TP10': 'tab:red'
    }
    
    session_names = list(results.keys())
    n_sessions = len(session_names)
    
    # Determine grid layout
    if n_sessions <= 2:
        nrows, ncols = 1, n_sessions
    elif n_sessions <= 4:
        nrows, ncols = 2, 2
    else:
        nrows = (n_sessions + 2) // 3
        ncols = 3
    
    fig, axes = plt.subplots(nrows, ncols, figsize=(5 * ncols, 4 * nrows))
    if n_sessions == 1:
        axes = [axes]
    else:
        axes = axes.flatten()
    
    # Find global min/max across all sessions and channels
    all_psd_db = []
    for res in results.values():
        for ch_name in CHANNEL_NAMES:
            if ch_name in res['channels']:
                psd = res['channels'][ch_name]['psd']
                psd_db = 10 * np.log10(psd + 1e-20)
                all_psd_db.extend(psd_db)
    
    y_min = np.floor(np.min(all_psd_db) / 10) * 10
    y_max = np.ceil(np.max(all_psd_db) / 10) * 10
    
    for idx, session_name in enumerate(session_names):
        ax = axes[idx]
        res = results[session_name]
        
        # Shade frequency bands
        for band_name, (low, high) in plot_bands.items():
            color, alpha = band_colors_fill[band_name]
            ax.axvspan(low, high, alpha=alpha, color=color)
        
        for ch_name in CHANNEL_NAMES:
            if ch_name not in res['channels']:
                continue
            
            ch_data = res['channels'][ch_name]
            freqs = ch_data['freqs']
            psd = ch_data['psd']
            psd_db = 10 * np.log10(psd + 1e-20)
            
            ax.plot(freqs, psd_db, color=channel_colors[ch_name], linewidth=1.2,
                    label=f"{ch_name} (TBR={ch_data['tbr']:.2f})")
        
        ax.axhline(y=0, color='gray', linestyle='--', alpha=0.5)
        ax.set_xlabel('Frequency (Hz)')
        ax.set_ylabel('PSD (dB uV^2/Hz)')
        ax.set_title(session_name)
        ax.set_xlim([0, 50])
        ax.set_ylim([y_min, y_max])
        ax.grid(True, alpha=0.3)
        ax.legend(loc='upper right', fontsize=7)
    
    # Hide unused subplots
    for idx in range(n_sessions, len(axes)):
        axes[idx].set_visible(False)
    
    # Add band legend
    band_legend_handles = [
        plt.Rectangle((0, 0), 1, 1, fc=band_colors_fill[b][0], alpha=0.4, label=b.capitalize())
        for b in plot_bands.keys()
    ]
    fig.legend(handles=band_legend_handles, loc='lower center', ncol=5,
               fontsize=9, frameon=True, title='Frequency Bands')
    
    plt.suptitle('Power Spectral Density by Session (Channels Overlaid)', fontsize=12)
    plt.tight_layout()
    plt.subplots_adjust(bottom=0.12)
    
    filepath = Path(output_dir) / 'psd_by_session.png'
    plt.savefig(filepath, dpi=150)
    plt.close()


def plot_psd_all_sessions(results, output_dir='plots'):
    """Plot combined PSD charts."""
    plot_psd_combined(results, output_dir)
    plot_psd_by_session(results, output_dir)


def plot_tbr_comparison(results, output_dir='plots'):
    """
    Bar plot comparing TBR across sessions.
    """
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    
    sessions = list(results.keys())
    median_tbr = [results[s]['tbr_median'] for s in sessions]
    std_tbr = [results[s]['tbr_std'] for s in sessions]
    
    fig, ax = plt.subplots(figsize=(10, 6))
    
    x = np.arange(len(sessions))
    colors = plt.cm.tab10(np.linspace(0, 1, len(sessions)))
    
    bars = ax.bar(x, median_tbr, yerr=std_tbr, capsize=5,
                  color=colors, edgecolor='black', alpha=0.8)
    
    ax.set_xlabel('Session')
    ax.set_ylabel('Theta/Beta Ratio (θ/β)')
    ax.set_title('TBR Comparison Across Sessions')
    ax.set_xticks(x)
    ax.set_xticklabels(sessions, rotation=45, ha='right')
    ax.grid(True, axis='y', alpha=0.3)
    
    # Add value labels
    for bar, val in zip(bars, median_tbr):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.1,
                f'{val:.2f}', ha='center', va='bottom', fontsize=10)
    
    plt.tight_layout()
    
    filepath = Path(output_dir) / 'tbr_comparison.png'
    plt.savefig(filepath, dpi=150)
    plt.close()


def plot_bandpower_comparison(results, output_dir='plots', use_relative=True):
    """
    Stacked bar chart of band power distribution.
    """
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    
    power_type = 'relative' if use_relative else 'absolute'
    
    # Collect data
    data = []
    for session_name, res in results.items():
        for ch_name, ch_data in res['channels'].items():
            row = {'session': session_name, 'channel': ch_name}
            for band_name in BANDS.keys():
                row[band_name] = ch_data['bandpowers'][power_type][band_name]
            data.append(row)
    
    df = pd.DataFrame(data)
    
    # Create combined label
    df['label'] = df['session'] + '\n' + df['channel']
    
    # Plot
    fig, ax = plt.subplots(figsize=(14, 8))
    
    band_colors = {
        'delta': 'gray',
        'theta': 'blue',
        'alpha': 'green',
        'beta': 'red',
        'gamma': 'purple'
    }
    
    x = np.arange(len(df))
    bottom = np.zeros(len(df))
    
    for band_name in BANDS.keys():
        values = df[band_name].values
        ax.bar(x, values, bottom=bottom, label=band_name, 
               color=band_colors[band_name], alpha=0.8)
        bottom += values
    
    ax.set_xlabel('Session / Channel')
    
    if use_relative:
        ax.set_ylabel('Relative Power (fraction)')
        ax.set_title('Band Power Distribution (Relative)')
    else:
        ax.set_ylabel('Absolute Power (µV²)')
        ax.set_title('Band Power Distribution (Absolute)')
    
    ax.set_xticks(x)
    ax.set_xticklabels(df['label'], rotation=45, ha='right', fontsize=8)
    ax.legend(loc='upper right')
    ax.grid(True, axis='y', alpha=0.3)
    
    plt.tight_layout()
    
    suffix = 'relative' if use_relative else 'absolute'
    filepath = Path(output_dir) / f'bandpower_{suffix}.png'
    plt.savefig(filepath, dpi=150)
    plt.close()


# =============================================================================
# DATA EXPORT
# =============================================================================

def export_psd_data(results, output_dir='psd_data'):
    """Export raw PSD curves to CSV files."""
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    
    for session_name, res in results.items():
        safe_name = session_name.replace('.csv', '').replace(' ', '_')
        
        # Combine all channels into one dataframe
        psd_df = None
        
        for ch_name, ch_data in res['channels'].items():
            freqs = ch_data['freqs']
            psd = ch_data['psd']
            psd_db = 10 * np.log10(psd + 1e-20)
            
            if psd_df is None:
                psd_df = pd.DataFrame({'frequency_hz': freqs})
            
            psd_df[f'{ch_name}_power'] = psd
            psd_df[f'{ch_name}_power_dB'] = psd_db
        
        filepath = Path(output_dir) / f'psd_{safe_name}.csv'
        psd_df.to_csv(filepath, index=False)


def export_bandpower_data(results, output_path='bandpower_summary.csv'):
    """Export band power summary for all sessions."""
    rows = []
    
    for session_name, res in results.items():
        for ch_name, ch_data in res['channels'].items():
            row = {
                'session': session_name,
                'channel': ch_name,
                'tbr': ch_data['tbr'],
                'total_power': ch_data['bandpowers']['total']
            }
            
            # Add absolute and relative powers
            for band_name in BANDS.keys():
                row[f'{band_name}_absolute'] = ch_data['bandpowers']['absolute'][band_name]
                row[f'{band_name}_relative'] = ch_data['bandpowers']['relative'][band_name]
            
            rows.append(row)
    
    df = pd.DataFrame(rows)
    df.to_csv(output_path, index=False)


def results_to_dataframe(all_results):
    """Convert results dict to summary DataFrame."""
    rows = []
    for name, res in all_results.items():
        row = {
            'session': name,
            'duration_sec': res['duration_sec'],
            'n_samples': res['n_samples'],
            'tbr_median': res['tbr_median'],
            'tbr_mean': res['tbr_mean'],
            'tbr_std': res['tbr_std']
        }
        # Add per-channel TBR
        for ch_name, ch_data in res['channels'].items():
            row[f'{ch_name}_tbr'] = ch_data['tbr']
            row[f'{ch_name}_theta'] = ch_data['bandpowers']['absolute']['theta']
            row[f'{ch_name}_beta'] = ch_data['bandpowers']['absolute']['beta']
        
        rows.append(row)
    
    return pd.DataFrame(rows)


def print_summary(results):
    """Print a summary table of results."""
    print("\n" + "=" * 70)
    print("SUMMARY")
    print("=" * 70)
    print(f"{'Session':<40} {'Duration':>10} {'TBR':>10}")
    print("-" * 70)
    
    for name, res in results.items():
        duration = f"{res['duration_sec']:.0f}s"
        tbr = f"{res['tbr_median']:.3f}"
        print(f"{name:<40} {duration:>10} {tbr:>10}")
    
    print("-" * 70)


# =============================================================================
# MAIN
# =============================================================================

if __name__ == "__main__":
    # Parse command line arguments
    if len(sys.argv) < 2:
        print("Usage: python eeg_analysis.py <folder_name>")
        print("Example: python eeg_analysis.py snow")
        sys.exit(1)
    
    input_folder = sys.argv[1]
    output_folder = f"{input_folder}_output"
    
    # Create output directory
    Path(output_folder).mkdir(parents=True, exist_ok=True)
    
    # Load all sessions
    sessions = load_all_sessions(data_dir=input_folder)
    
    # Analyze all sessions (skip quality filter - often unreliable)
    results = analyze_all_sessions(sessions, skip_quality_filter=True)
    
    if not results:
        print("ERROR: No valid results to analyze")
        sys.exit(1)
    
    # Print summary
    print_summary(results)
    
    # Setup output directories
    plots_dir = Path(output_folder) / 'plots'
    psd_dir = Path(output_folder) / 'psd_data'
    
    # Generate plots
    plot_psd_all_sessions(results, output_dir=plots_dir)
    plot_tbr_comparison(results, output_dir=plots_dir)
    plot_bandpower_comparison(results, output_dir=plots_dir, use_relative=True)
    plot_bandpower_comparison(results, output_dir=plots_dir, use_relative=False)
    plot_diagnostic_comparison(results, plots_dir)
    
    # Generate diagnostic report
    generate_diagnostic_report(results, output_folder)
    
    # Export data
    export_psd_data(results, output_dir=psd_dir)
    export_bandpower_data(results, output_path=Path(output_folder) / 'bandpower_summary.csv')
    
    df_results = results_to_dataframe(results)
    df_results.to_csv(Path(output_folder) / 'tbr_results.csv', index=False)
    
    print(f"\nOutput saved to: {output_folder}/")
