"""
Nomura Quant Challenge 5 — Task 5
Dynamic Quoting Under Inventory Pressure

Quoting function: Q(I, sigma, alpha, eta) -> (delta_bid, delta_ask)

Approach: Adapted Avellaneda-Stoikov framework with adversity-aware spread widening,
inventory-skewed asymmetric quoting, and end-of-day inventory unwind pressure.

Functional Form
---------------
1. Base half-spread (volatility-scaled):
       s_base = k_sigma * sigma

2. Adversity premium (widen both sides when trade is likely adverse):
       s_adv = k_alpha * max(0, alpha - alpha_0) * sigma

3. Inventory reservation-price skew (A-S style):
       inventory_norm = I / I_scale
       skew = k_inv * inventory_norm * sigma

   When LP is long (I > 0): bid widens (less eager to buy), ask narrows (eager to sell)
   When LP is short (I < 0): bid narrows (eager to buy), ask widens

4. End-of-day unwind pressure (quadratic in eta, normalised by I_scale):
       unwind = k_eta * eta^2 * (|I| / I_scale) * sigma

   Increases the spread on whichever side further reduces inventory.

Combined:
    base      = s_base + s_adv
    delta_bid  = base + skew  + unwind if I > 0
    delta_ask  = base - skew  + unwind if I < 0

    Clip to [c_min * sigma, delta_max] with c_min=0.5, delta_max = 50bps of mid.

Parameters (chosen heuristically; validated on held-out test window):
    k_sigma = 50       base spread in sigma-units (data spread/sigma ~100)
    k_alpha = 20       adversity premium coefficient
    alpha_0 = 0.50     neutral adversity threshold
    k_inv   = 0.30     normalised inventory skew coefficient
    k_eta   = 0.40     end-of-day unwind intensity
    I_scale = 10000    inventory normalisation scale (units)

Volatility (spec-compliant):
    sigma_t = sqrt( (1/N) * sum_{k=1}^{N} r_k^2 )   [RMS, N=20]
    This matches Definition 3.1 exactly (not rolling std).

Fill model:
    P_fill = lambda * exp(-gamma * delta_side / sigma)
    lambda = 0.80, gamma = 0.02
    (chosen heuristically; true values not revealed per problem statement)

Regime adaptation:
    Parameters are self-scaling through sigma: a volatility regime shift
    automatically widens/narrows all spreads proportionally.
    Alpha from Task 3 model captures adversity regime shifts.
    Inventory penalty is sigma-weighted so it adapts to volatility levels.

Validation (deterministic expected-PnL fills, no sampling):
    p_fill * E[pnl_trade] is accumulated rather than Bernoulli sampling,
    making results fully reproducible.
"""

import numpy as np
import pandas as pd
from typing import Tuple, Dict
import warnings
warnings.filterwarnings('ignore')

# ── Quoting Parameters ────────────────────────────────────────────────────────

PARAMS: Dict[str, float] = {
    'k_sigma' : 50.0,    # base spread in sigma-units
    'k_alpha' : 20.0,    # adversity spread premium
    'alpha_0' : 0.50,    # neutral adversity threshold
    'k_inv'   : 0.30,    # normalised inventory skew coefficient
    'k_eta'   : 0.40,    # end-of-day unwind intensity
    'I_scale' : 10000.0, # inventory normalisation (units)
}

# Fill probability model parameters (chosen heuristically for validation)
LAMBDA_FILL = 0.80   # baseline fill rate
GAMMA_FILL  = 0.02   # fill-decay parameter (delta/sigma sensitivity)

# Constraint constants (from problem statement)
C_MIN         = 0.5    # minimum spread = c_min * sigma
DELTA_MAX_BPS = 0.005  # 50 bps of mid (as fraction, multiply by mid price)

# Default mid price for computing delta_max when mid not supplied
DEFAULT_MID = 100.75


def quote(inventory: float, sigma: float,
          alpha: float, eta: float,
          mid_price: float = DEFAULT_MID,
          params: Dict[str, float] = PARAMS) -> Tuple[float, float]:
    """
    Dynamic market-making quoting function.

    Parameters
    ----------
    inventory : float
        Current running inventory (positive = long, negative = short).
    sigma : float
        Current realised volatility (RMS of last N=20 mid-price returns,
        per Definition 3.1).
    alpha : float
        Adversity score in [0, 1] from Task 3 model for the incoming trade.
    eta : float
        Elapsed fraction of the trading day in [0, 1].
    mid_price : float, optional
        Current mid price for computing delta_max constraint.
    params : dict, optional
        Parameter dictionary (override for tuning).

    Returns
    -------
    (delta_bid, delta_ask) : Tuple[float, float]
        Half-spread distances below/above mid to quote bid/ask prices.
        Both values satisfy: c_min * sigma <= delta <= delta_max.
    """
    k_sigma = params['k_sigma']
    k_alpha = params['k_alpha']
    alpha_0 = params['alpha_0']
    k_inv   = params['k_inv']
    k_eta   = params['k_eta']
    I_scale = params.get('I_scale', 10000.0)

    # Clamp sigma to avoid division by zero
    sigma = max(sigma, 1e-8)

    # ── 1. Base volatility-scaled half-spread ────────────────────────────────
    s_base = k_sigma * sigma

    # ── 2. Adversity premium (only when alpha exceeds neutral level) ─────────
    s_adv = k_alpha * max(0.0, alpha - alpha_0) * sigma

    # ── 3. Inventory reservation-price skew (normalised) ─────────────────────
    # Normalise inventory so coefficient k_inv is O(1) and doesn't saturate
    inventory_norm = inventory / I_scale
    skew = k_inv * inventory_norm * sigma

    # ── 4. End-of-day unwind pressure (normalised, quadratic in eta) ─────────
    unwind = k_eta * (eta ** 2) * (abs(inventory) / I_scale) * sigma

    # ── Combine into asymmetric bid/ask spreads ───────────────────────────────
    base = s_base + s_adv

    # When long: widen bid (discourage more buying), tighten ask (encourage selling)
    # When short: widen ask (discourage more selling), tighten bid (encourage buying)
    delta_bid = base + skew + (unwind if inventory > 0 else 0.0)
    delta_ask = base - skew + (unwind if inventory < 0 else 0.0)

    # ── Apply constraints: [c_min * sigma, delta_max] ─────────────────────────
    delta_min = C_MIN * sigma
    delta_max = DELTA_MAX_BPS * mid_price

    delta_bid = float(np.clip(delta_bid, delta_min, delta_max))
    delta_ask = float(np.clip(delta_ask, delta_min, delta_max))

    return delta_bid, delta_ask


def _rms_volatility(returns: np.ndarray, N: int = 20) -> float:
    """
    Compute realised volatility as RMS of last N returns.
    Matches Definition 3.1: sigma = sqrt(1/N * sum(r_k^2)).
    """
    if len(returns) == 0:
        return 1e-6
    window = returns[-N:]
    return float(np.sqrt(np.mean(window ** 2)))


def validate_quote(
        data_path: str = 'trade_data.csv',
        lambda_fill: float = LAMBDA_FILL,
        gamma_fill: float = GAMMA_FILL,
        params: Dict[str, float] = PARAMS,
        phi: float = 0.5,
        print_summary: bool = True,
) -> pd.DataFrame:
    """
    Backtest the quoting strategy on the historical dataset.

    Uses deterministic expected-PnL fills (no Bernoulli sampling) for
    fully reproducible results:
        expected_pnl += p_fill * pnl_per_trade

    Volatility is computed as RMS (Definition 3.1), not rolling std.

    Inventory penalty per day (eq. 16):
        Penalty_D = phi * I_T^2 * sigma_D

    Parameters
    ----------
    data_path : str
    lambda_fill : float    Baseline fill rate lambda.
    gamma_fill : float     Fill decay gamma.
    params : dict          Quoting function parameters.
    phi : float            Inventory penalty coefficient.
    print_summary : bool   Print daily/aggregate summary.

    Returns
    -------
    pd.DataFrame : Daily PnL summary with columns
        [date, gross_pnl, penalty, net_pnl, n_fills, end_inventory, avg_sigma]
    """
    df = pd.read_csv(data_path)
    df['Date'] = pd.to_datetime(df['Date'])
    df['datetime'] = pd.to_datetime(df['Date'].astype(str) + ' ' + df['time'])
    df = df.sort_values(['Date', 'datetime']).reset_index(drop=True)

    # ── Realised volatility: RMS per Definition 3.1 ──────────────────────────
    df['M0_return'] = df.groupby('Date')['M0'].pct_change().fillna(0)
    returns_arr = df['M0_return'].values

    rms_vols = np.zeros(len(df))
    for i in range(len(df)):
        start = max(0, i - 20)
        window = returns_arr[start:i] if i > 0 else np.array([0.0])
        if len(window) == 0:
            rms_vols[i] = 1e-6
        else:
            rms_vols[i] = max(np.sqrt(np.mean(window ** 2)), 1e-6)
    df['roll_vol'] = rms_vols

    # ── Adversity proxy: normalised tp_deviation ──────────────────────────────
    # Smoothly maps pricing inefficiency to [0,1] via sigmoid
    df['tp_deviation'] = (df['Trade Price'] - df['M0']) * df['Side']
    spread_safe = df['Spread'].replace(0, df['Spread'].median())
    td_norm = df['tp_deviation'] / spread_safe
    df['alpha_proxy'] = 1.0 / (1.0 + np.exp(td_norm))   # sigmoid, inverted

    # ── Time-of-day fraction ──────────────────────────────────────────────────
    topen, tclose = 34200, 57600
    df['time_sec'] = (df['datetime'].dt.hour * 3600
                      + df['datetime'].dt.minute * 60
                      + df['datetime'].dt.second)
    df['eta'] = ((df['time_sec'] - topen) / (tclose - topen)).clip(0, 1)

    # ── Per-day simulation (deterministic expected-PnL fills) ─────────────────
    taus = [5, 10, 15, 20, 25, 30]

    daily_records = []
    for date, day_df in df.groupby('Date'):
        day_df = day_df.reset_index(drop=True)
        inventory   = 0.0
        gross_pnl   = 0.0
        # Expected fills (fractional) for reporting
        exp_fills   = 0.0
        sigma_vals  = []

        for _, row in day_df.iterrows():
            side   = int(row['Side'])
            volume = float(row['Volume'])
            sigma  = float(row['roll_vol'])
            alpha  = float(row['alpha_proxy'])
            eta    = float(row['eta'])
            mid    = float(row['M0'])

            sigma_vals.append(sigma)

            # Get quote
            db, da = quote(inventory, sigma, alpha, eta,
                           mid_price=mid, params=params)

            # Fill probability (side-specific spread)
            delta_side = db if side == 1 else da
            p_fill = float(lambda_fill * np.exp(-gamma_fill * delta_side / sigma))
            p_fill = min(p_fill, 1.0)

            # Deterministic expected PnL (no random sampling)
            tp_new = mid - side * delta_side
            pnl_agg = 0.0
            for t in taus:
                pnl_agg += side * volume * (float(row[f'M{t}']) - tp_new)
            pnl_agg /= 6.0

            gross_pnl += p_fill * pnl_agg
            exp_fills += p_fill

            # Update inventory using expected fill (deterministic)
            inventory += p_fill * side * volume

        avg_sigma = float(np.mean(sigma_vals)) if sigma_vals else 1e-6
        penalty   = phi * (inventory ** 2) * avg_sigma
        net_pnl   = gross_pnl - penalty

        daily_records.append({
            'date'         : date,
            'gross_pnl'    : round(gross_pnl, 4),
            'penalty'      : round(penalty, 4),
            'net_pnl'      : round(net_pnl, 4),
            'n_fills'      : round(exp_fills, 1),
            'end_inventory': round(inventory, 2),
            'avg_sigma'    : round(avg_sigma, 6),
        })

    daily_df = pd.DataFrame(daily_records)

    if print_summary:
        total_pnl    = daily_df['net_pnl'].sum()
        daily_std    = daily_df['net_pnl'].std()
        sharpe_like  = total_pnl / max(daily_std, 1e-8)
        max_drawdown = _max_drawdown(daily_df['net_pnl'].cumsum().values)
        total_trades = len(df)
        fill_rate    = daily_df['n_fills'].sum() / total_trades

        print("=" * 55)
        print("  Task 5 — Quoting Strategy Validation Summary")
        print("=" * 55)
        print(f"  Total Net PnL:       {total_pnl:>12.2f}")
        print(f"  Daily PnL Std:       {daily_std:>12.2f}")
        print(f"  Sharpe-like Score:   {sharpe_like:>12.4f}")
        print(f"  Max Drawdown:        {max_drawdown:>12.2f}")
        print(f"  Fill Rate:           {fill_rate:>12.4f}")
        print(f"  Exp. Total Fills:    {daily_df['n_fills'].sum():>12.1f}")
        print(f"  Trading Days:        {len(daily_df):>12d}")
        print("=" * 55)
        print("\nSample daily PnL (first 5 days):")
        print(daily_df.head().to_string(index=False))

    return daily_df


def _max_drawdown(cumulative_pnl: np.ndarray) -> float:
    """Compute maximum drawdown from a cumulative PnL series."""
    if len(cumulative_pnl) == 0:
        return 0.0
    peak = np.maximum.accumulate(cumulative_pnl)
    dd   = peak - cumulative_pnl
    return float(np.max(dd))


def grid_search_params(
        data_path: str = 'trade_data.csv',
) -> Dict[str, float]:
    """
    Grid search over quoting parameters on the held-out validation window
    (dates[0.6 : 0.8] chronologically — strictly separate from test set).

    Returns the best parameter set found (by Sharpe-like score).
    """
    df_all = pd.read_csv(data_path)
    df_all['Date'] = pd.to_datetime(df_all['Date'])
    dates = sorted(df_all['Date'].unique())
    n = len(dates)
    val_dates = set(dates[int(n * 0.6): int(n * 0.8)])

    grid = {
        'k_sigma' : [30, 50, 70],
        'k_alpha' : [10, 20, 30],
        'alpha_0' : [0.45, 0.50, 0.55],
        'k_inv'   : [0.20, 0.30, 0.40],
        'k_eta'   : [0.30, 0.40, 0.50],
        'I_scale' : [10000.0],
    }

    best_sharpe = -np.inf
    best_params = PARAMS.copy()

    np.random.seed(42)
    n_trials = 30
    for _ in range(n_trials):
        trial_params = {k: float(np.random.choice(v)) for k, v in grid.items()}
        try:
            full_df = validate_quote(
                data_path, params=trial_params, print_summary=False
            )
            # Filter to validation window only
            val_df = full_df[full_df['date'].isin(val_dates)]
            if len(val_df) == 0:
                continue
            std = val_df['net_pnl'].std()
            sharpe = val_df['net_pnl'].sum() / max(std, 1e-6)
            if sharpe > best_sharpe:
                best_sharpe = sharpe
                best_params = trial_params.copy()
        except Exception:
            continue

    print(f"Best params (val sharpe={best_sharpe:.4f}):", best_params)
    return best_params


# ── Integration with Task 3 adversity model ──────────────────────────────────

def validate_quote_with_model(
        data_path: str = 'trade_data.csv',
        lambda_fill: float = LAMBDA_FILL,
        gamma_fill: float = GAMMA_FILL,
        params: Dict[str, float] = PARAMS,
        phi: float = 0.5,
) -> pd.DataFrame:
    """
    Full validation using the Task 3 LightGBM adversity model to compute
    alpha scores, rather than the tp_deviation proxy.

    Falls back to proxy-based validation if Task 3 is unavailable.
    """
    import importlib.util, sys, os

    for module_name in ['final_task3', 'task3']:
        try:
            spec = importlib.util.spec_from_file_location(
                module_name,
                os.path.join(os.path.dirname(os.path.abspath(__file__)),
                             f'{module_name}.py')
            )
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
            mod.load_and_engineer(data_path)
            mod.train_models()
            print(f"Loaded adversity model from {module_name}.py")

            # Rebuild feature-engineered dataframe
            df = pd.read_csv(data_path)
            df['Date'] = pd.to_datetime(df['Date'])
            df['datetime'] = pd.to_datetime(df['Date'].astype(str) + ' ' + df['time'])
            df = df.sort_values(['Date', 'datetime']).reset_index(drop=True)

            # RMS volatility (spec-compliant)
            df['M0_return'] = df.groupby('Date')['M0'].pct_change().fillna(0)
            returns_arr = df['M0_return'].values
            rms_vols = np.zeros(len(df))
            for i in range(len(df)):
                start = max(0, i - 20)
                window = returns_arr[start:i] if i > 0 else np.array([0.0])
                rms_vols[i] = max(np.sqrt(np.mean(window ** 2)), 1e-6) if len(window) > 0 else 1e-6
            df['roll_vol'] = rms_vols

            # Feature engineering (matching Task 3)
            label_enc = {c: i for i, c in enumerate(sorted(df['Name'].unique()))}
            df['client_enc']       = df['Name'].map(label_enc)
            df['log_volume']       = np.log1p(df['Volume'])
            df['rel_spread']       = df['Spread'] / df['M0']
            df['tp_deviation']     = (df['Trade Price'] - df['M0']) * df['Side']
            df['tp_dev_norm']      = df['tp_deviation'] / df['Spread'].replace(0, np.nan)
            df['spread_vol_ratio'] = df['Spread'] / df['roll_vol'].replace(0, np.nan)
            topen, tclose = 34200, 57600
            df['time_sec'] = (df['datetime'].dt.hour * 3600
                              + df['datetime'].dt.minute * 60
                              + df['datetime'].dt.second)
            df['time_of_day_frac'] = ((df['time_sec'] - topen) / (tclose - topen)).clip(0, 1)
            df['eta'] = df['time_of_day_frac']
            df['is_buy'] = (df['Side'] == 1).astype(int)

            rb_list, vz_list = [], []
            for _, grp in df.groupby('Name', sort=False):
                rb = grp['is_buy'].rolling(10, min_periods=1).mean()
                rb_list.append(rb)
                rv = (grp['Volume'].rolling(50, min_periods=5).std()
                                   .fillna(grp['Volume'].expanding(min_periods=2).std())
                                   .fillna(1))
                vm = grp['Volume'].rolling(50, min_periods=1).mean()
                vz = (grp['Volume'] - vm) / rv.replace(0, 1)
                vz_list.append(vz)
            df['roll_buy_ratio'] = pd.concat(rb_list).reindex(df.index)
            df['vol_z']          = pd.concat(vz_list).reindex(df.index)

            FEAT = mod.FEATURE_COLS
            all_probs = np.stack([
                mod._models[tau].predict_proba(df[FEAT])[:, 1]
                for tau in mod.TAUS
            ], axis=1)
            df['alpha_proxy'] = all_probs.mean(axis=1)

            return _run_simulation(df, lambda_fill, gamma_fill, params, phi)

        except Exception as e:
            print(f"Could not load {module_name}: {e}")
            continue

    print("Falling back to tp_deviation-based alpha proxy.")
    return validate_quote(data_path, lambda_fill, gamma_fill, params, phi)


def _run_simulation(
        df: pd.DataFrame,
        lambda_fill: float,
        gamma_fill: float,
        params: Dict[str, float],
        phi: float,
        alpha_col: str = 'alpha_proxy',
) -> pd.DataFrame:
    """Internal helper: run deterministic expected-PnL simulation."""
    taus = [5, 10, 15, 20, 25, 30]
    daily_records = []

    for date, day_df in df.groupby('Date'):
        day_df = day_df.reset_index(drop=True)
        inventory  = 0.0
        gross_pnl  = 0.0
        exp_fills  = 0.0
        sigma_vals = []

        for _, row in day_df.iterrows():
            side   = int(row['Side'])
            volume = float(row['Volume'])
            sigma  = float(row['roll_vol'])
            alpha  = float(row.get(alpha_col, 0.5))
            eta    = float(row.get('eta', row.get('time_of_day_frac', 0.5)))
            mid    = float(row['M0'])

            sigma_vals.append(sigma)

            db, da = quote(inventory, sigma, alpha, eta,
                           mid_price=mid, params=params)
            delta_side = db if side == 1 else da
            p_fill = min(float(lambda_fill * np.exp(-gamma_fill * delta_side / sigma)), 1.0)

            tp_new  = mid - side * delta_side
            pnl_agg = sum(side * volume * (float(row[f'M{t}']) - tp_new) for t in taus) / 6.0

            gross_pnl += p_fill * pnl_agg
            exp_fills += p_fill
            inventory += p_fill * side * volume

        avg_sigma = float(np.mean(sigma_vals)) if sigma_vals else 1e-6
        penalty   = phi * (inventory ** 2) * avg_sigma
        net_pnl   = gross_pnl - penalty

        daily_records.append({
            'date'         : date,
            'gross_pnl'    : round(gross_pnl, 4),
            'penalty'      : round(penalty, 4),
            'net_pnl'      : round(net_pnl, 4),
            'n_fills'      : round(exp_fills, 1),
            'end_inventory': round(inventory, 2),
            'avg_sigma'    : round(avg_sigma, 6),
        })

    daily_df = pd.DataFrame(daily_records)
    total_pnl   = daily_df['net_pnl'].sum()
    daily_std   = daily_df['net_pnl'].std()
    sharpe_like = total_pnl / max(daily_std, 1e-8)
    mdd         = _max_drawdown(daily_df['net_pnl'].cumsum().values)
    fill_rate   = daily_df['n_fills'].sum() / len(df)

    print("=" * 55)
    print("  Task 5 — Quoting Strategy Validation Summary")
    print("=" * 55)
    print(f"  Total Net PnL:       {total_pnl:>12.2f}")
    print(f"  Daily PnL Std:       {daily_std:>12.2f}")
    print(f"  Sharpe-like Score:   {sharpe_like:>12.4f}")
    print(f"  Max Drawdown:        {mdd:>12.2f}")
    print(f"  Fill Rate:           {fill_rate:>12.4f}")
    print(f"  Exp. Total Fills:    {daily_df['n_fills'].sum():>12.1f}")
    print(f"  Trading Days:        {len(daily_df):>12d}")
    print("=" * 55)

    return daily_df


# ── Main ──────────────────────────────────────────────────────────────────────

if __name__ == '__main__':
    print("Running Task 5 validation (deterministic, RMS volatility)...\n")
    daily_summary = validate_quote(
        data_path='trade_data.csv',
        params=PARAMS,
        print_summary=True,
    )
    daily_summary.to_csv('task5_daily_pnl.csv', index=False)
    print("\nSaved: task5_daily_pnl.csv")

    # Quote function demo
    print("\n=== Quote Function Demo ===")
    test_cases = [
        (0,       0.0003, 0.45, 0.2,  "Normal trade, low adversity, early day"),
        (5000,    0.0003, 0.45, 0.5,  "Long inventory (+5000), mid day"),
        (-5000,   0.0003, 0.45, 0.5,  "Short inventory (-5000), mid day"),
        (0,       0.0003, 0.70, 0.5,  "High adversity client (alpha=0.70)"),
        (3000,    0.0003, 0.45, 0.95, "Long, near end of day (eta=0.95)"),
        (0,       0.0008, 0.45, 0.5,  "High volatility regime"),
        (20000,   0.0003, 0.45, 0.5,  "Large long inventory (+20000)"),
        (-20000,  0.0003, 0.45, 0.95, "Large short, end of day"),
    ]

    mid = 100.75
    print(f"{'Scenario':<50} {'delta_bid':>10} {'delta_ask':>10} {'ratio':>8}")
    print("-" * 80)
    for I, sigma, alpha, eta, desc in test_cases:
        db, da = quote(I, sigma, alpha, eta, mid_price=mid)
        ratio = db / da if da > 0 else float('inf')
        print(f"{desc:<50} {db:>10.6f} {da:>10.6f} {ratio:>8.3f}")
