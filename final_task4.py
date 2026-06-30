"""
Nomura Quant Challenge 5 — Task 4
Optimal Externalization Threshold

Strategy: Externalize trade if p_adverse > theta.
- Sweep theta in [0, 1] on the validation set per client per horizon.
- Select theta* that maximises total PnL on validation set.
- Report final PnL on held-out test set.
"""

import pandas as pd
import numpy as np
import lightgbm as lgb
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import warnings
warnings.filterwarnings('ignore')

DATA_PATH = 'trade_data.csv'
TAUS      = [5, 10, 15, 20, 25, 30]
CLIENTS   = ['A', 'B', 'C', 'D', 'E', 'F']

FEATURE_COLS = [
    'Side', 'Volume', 'log_volume', 'Spread', 'rel_spread',
    'tp_deviation', 'tp_dev_norm', 'roll_vol', 'spread_vol_ratio',
    'M0_return', 'time_of_day_frac', 'client_enc', 'is_buy',
    'roll_buy_ratio', 'vol_z',
]


def load_and_engineer(path: str = DATA_PATH) -> dict:
    df = pd.read_csv(path)
    df['Date'] = pd.to_datetime(df['Date'])
    df['datetime'] = pd.to_datetime(df['Date'].astype(str) + ' ' + df['time'])
    df = df.sort_values(['Date', 'datetime']).reset_index(drop=True)

    label_enc = {c: i for i, c in enumerate(sorted(df['Name'].unique()))}
    df['client_enc'] = df['Name'].map(label_enc)
    df['log_volume'] = np.log1p(df['Volume'])
    df['rel_spread'] = df['Spread'] / df['M0']
    df['tp_deviation'] = (df['Trade Price'] - df['M0']) * df['Side']
    df['tp_dev_norm']  = df['tp_deviation'] / df['Spread'].replace(0, np.nan)
    df['M0_return']    = df.groupby('Date')['M0'].pct_change().fillna(0)

    rolling_std   = df['M0_return'].rolling(20, min_periods=5).std()
    expanding_std = df['M0_return'].expanding(min_periods=2).std()
    df['roll_vol'] = rolling_std.fillna(expanding_std).fillna(0)
    df['spread_vol_ratio'] = df['Spread'] / df['roll_vol'].replace(0, np.nan)

    topen, tclose = 34200, 57600
    df['time_seconds']     = (df['datetime'].dt.hour * 3600
                               + df['datetime'].dt.minute * 60
                               + df['datetime'].dt.second)
    df['time_of_day_frac'] = ((df['time_seconds'] - topen)
                               / (tclose - topen)).clip(0, 1)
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

    for t in TAUS:
        pnl = df['Side'] * df['Volume'] * (df[f'M{t}'] - df['Trade Price'])
        df[f'adverse_{t}'] = (pnl < 0).astype(int)

    dates  = sorted(df['Date'].unique())
    n      = len(dates)
    tr_end = dates[int(n * 0.6) - 1]
    va_end = dates[int(n * 0.8) - 1]

    return {
        'train': df[df['Date'] <= tr_end].copy(),
        'val'  : df[(df['Date'] > tr_end) & (df['Date'] <= va_end)].copy(),
        'test' : df[df['Date'] > va_end].copy(),
    }


def train_models(splits: dict) -> dict:
    models = {}
    X_tr = splits['train'][FEATURE_COLS]
    X_va = splits['val'][FEATURE_COLS]
    params = dict(
        objective='binary', metric='binary_logloss',
        num_leaves=63, learning_rate=0.05, n_estimators=500,
        min_child_samples=50, subsample=0.8, colsample_bytree=0.8,
        reg_alpha=0.1, reg_lambda=0.1, random_state=42, n_jobs=-1, verbose=-1,
    )
    for tau in TAUS:
        m = lgb.LGBMClassifier(**params)
        m.fit(
            X_tr, splits['train'][f'adverse_{tau}'],
            eval_set=[(X_va, splits['val'][f'adverse_{tau}'])],
            callbacks=[lgb.early_stopping(50, verbose=False)],
        )
        models[tau] = m
    return models


def _pnl_series(df: pd.DataFrame, tau: int) -> np.ndarray:
    return (df['Side'] * df['Volume']
            * (df[f'M{tau}'] - df['Trade Price'])).values


def _pnl_at_theta(pnl: np.ndarray, probs: np.ndarray,
                  theta: float) -> float:
    """Sum of PnL for trades internalized (probs <= theta)."""
    return float(pnl[probs <= theta].sum())


def optimal_threshold(splits: dict, models: dict,
                      tau: int) -> dict:
    """
    Returns:
        Dictionary with keys:
            'theta': Dict[str, float]   client-specific optimal threshold
            'validation_pnl': float     total val PnL summed over clients at theta*
            'test_pnl': float           total test PnL at chosen theta*
    """
    theta_grid = np.linspace(0, 1, 201)
    val_df, test_df = splits['val'], splits['test']

    val_probs  = models[tau].predict_proba(val_df[FEATURE_COLS])[:, 1]
    test_probs = models[tau].predict_proba(test_df[FEATURE_COLS])[:, 1]
    val_pnl_a  = _pnl_series(val_df,  tau)
    test_pnl_a = _pnl_series(test_df, tau)

    thetas, val_pnls, test_pnls = {}, {}, {}

    for c in CLIENTS:
        vm = (val_df['Name'] == c).values
        tm = (test_df['Name'] == c).values

        curve   = [_pnl_at_theta(val_pnl_a[vm], val_probs[vm], th)
                   for th in theta_grid]
        best    = int(np.argmax(curve))
        theta_c = float(theta_grid[best])
        tp      = _pnl_at_theta(test_pnl_a[tm], test_probs[tm], theta_c)

        thetas[c]    = round(theta_c, 4)
        val_pnls[c]  = round(float(curve[best]), 4)
        test_pnls[c] = round(tp, 4)

    return {
        'theta'         : thetas,
        'validation_pnl': round(sum(val_pnls.values()),  4),
        'test_pnl'      : round(sum(test_pnls.values()), 4),
        '_val_by_client' : val_pnls,
        '_test_by_client': test_pnls,
    }


def plot_pnl_vs_theta(splits: dict, models: dict,
                      save_path: str = 'pnl_vs_theta_all.png') -> None:
    """
    Plots PnL_validation(theta) for all clients across all horizons.
    Saves figure to save_path.
    """
    theta_grid = np.linspace(0, 1, 201)
    colors = plt.cm.tab10(np.linspace(0, 1, len(CLIENTS)))
    val_df = splits['val']

    fig, axes = plt.subplots(2, 3, figsize=(18, 10))
    axes = axes.flatten()

    for idx, tau in enumerate(TAUS):
        ax = axes[idx]
        val_probs = models[tau].predict_proba(val_df[FEATURE_COLS])[:, 1]
        val_pnl_a = _pnl_series(val_df, tau)

        for ci, c in enumerate(CLIENTS):
            vm = (val_df['Name'] == c).values
            curve = [_pnl_at_theta(val_pnl_a[vm], val_probs[vm], th)
                     for th in theta_grid]
            best  = int(np.argmax(curve))
            theta_c = round(theta_grid[best], 2)
            ax.plot(theta_grid, curve, color=colors[ci],
                    label=f'{c}(\u03b8*={theta_c:.2f})')
            ax.axvline(theta_grid[best], color=colors[ci],
                       linestyle='--', alpha=0.4, linewidth=0.8)

        ax.axhline(0, color='black', linewidth=0.6, linestyle=':')
        ax.set_title(f'\u03c4={tau}s', fontsize=12, fontweight='bold')
        ax.set_xlabel('\u03b8', fontsize=10)
        ax.set_ylabel('Val PnL', fontsize=10)
        ax.legend(fontsize=7, loc='upper left')
        ax.grid(True, alpha=0.3)

    fig.suptitle('PnL\u209f\u2090\u2097\u1d35\u1d30\u1d2c\u1d35\u1d3c\u1d3f(\u03b8) \u2014 All Horizons (per-client)',
                 fontsize=14, fontweight='bold')
    plt.tight_layout()
    fig.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f"Saved: {save_path}")


if __name__ == '__main__':
    splits = load_and_engineer(DATA_PATH)
    models = train_models(splits)

    # Generate plot
    plot_pnl_vs_theta(splits, models, 'pnl_vs_theta_all.png')

    # Generate results CSV
    rows = []
    for tau in TAUS:
        result = optimal_threshold(splits, models, tau)
        for c in CLIENTS:
            rows.append({
                'client'   : f'Client{c}',
                '\u03c4'   : tau,
                '\u03b8*'  : result['theta'][c],
                'final_pnl': result['_test_by_client'][c],
            })

    task4_df = pd.DataFrame(rows)
    task4_df.to_csv('task4_results.csv', index=False)
    print("Saved: task4_results.csv")
    print(task4_df.to_string(index=False))
