"""
Nomura Quant Challenge 5 — Task 3
Adversity Prediction Model

Model: LightGBM binary classifier, one per horizon tau.
Train/Val/Test split: 60/20/20 by date (chronological).

Feature vector (index -> feature name):
  0  Side             Buy/sell from LP perspective (+1/-1)
  1  Volume           Raw trade volume
  2  log_volume       log(1 + Volume); reduces right-skew
  3  Spread           Bid-ask spread at trade time
  4  rel_spread       Spread / M0; normalises spread across price levels
  5  tp_deviation     (TP - M0) * side; signed LP pricing efficiency
  6  tp_dev_norm      tp_deviation / Spread; position within spread
  7  roll_vol         20-trade rolling std of M0 returns (realised vol)
  8  spread_vol_ratio Spread / roll_vol; vol-adjusted spread width
  9  M0_return        Intraday mid-price momentum (pct_change per date)
  10 time_of_day_frac Elapsed fraction of trading day [0, 1]
  11 client_enc       Label-encoded client identity
  12 is_buy           Binary: 1 if LP buys, 0 if LP sells
  13 roll_buy_ratio   10-trade rolling mean of is_buy per client
  14 vol_z            Volume z-score (50-trade rolling, per client)
"""

import pandas as pd
import numpy as np
import lightgbm as lgb
from sklearn.metrics import accuracy_score, precision_score, recall_score, log_loss
import warnings
warnings.filterwarnings('ignore')

DATA_PATH   = 'trade_data.csv'
TAUS        = [5, 10, 15, 20, 25, 30]
CLIENTS     = ['A', 'B', 'C', 'D', 'E', 'F']

FEATURE_COLS = [
    'Side', 'Volume', 'log_volume', 'Spread', 'rel_spread',
    'tp_deviation', 'tp_dev_norm', 'roll_vol', 'spread_vol_ratio',
    'M0_return', 'time_of_day_frac', 'client_enc', 'is_buy',
    'roll_buy_ratio', 'vol_z',
]

_splits: dict = {}
_models: dict = {}


def load_and_engineer(path: str = DATA_PATH) -> pd.DataFrame:
    """Load trade data and engineer all features. Populates _splits global."""
    global _splits

    df = pd.read_csv(path)
    df['Date'] = pd.to_datetime(df['Date'])
    df['datetime'] = pd.to_datetime(df['Date'].astype(str) + ' ' + df['time'])
    df = df.sort_values(['Date', 'datetime']).reset_index(drop=True)

    # Client encoding
    label_enc = {c: i for i, c in enumerate(sorted(df['Name'].unique()))}
    df['client_enc'] = df['Name'].map(label_enc)

    # Volume features
    df['log_volume'] = np.log1p(df['Volume'])

    # Spread features
    df['rel_spread'] = df['Spread'] / df['M0']

    # Trade-price deviation from mid (signed by LP side)
    df['tp_deviation'] = (df['Trade Price'] - df['M0']) * df['Side']
    df['tp_dev_norm']  = df['tp_deviation'] / df['Spread'].replace(0, np.nan)

    # Intraday momentum
    df['M0_return'] = df.groupby('Date')['M0'].pct_change().fillna(0)

    # Realised volatility — rolling then expanding to avoid look-ahead NaN fill
    rolling_std   = df['M0_return'].rolling(20, min_periods=5).std()
    expanding_std = df['M0_return'].expanding(min_periods=2).std()
    df['roll_vol'] = rolling_std.fillna(expanding_std).fillna(0)

    df['spread_vol_ratio'] = df['Spread'] / df['roll_vol'].replace(0, np.nan)

    # Time-of-day fraction
    topen, tclose = 34200, 57600      # 09:30 and 16:00 in seconds
    df['time_seconds']     = (df['datetime'].dt.hour * 3600
                               + df['datetime'].dt.minute * 60
                               + df['datetime'].dt.second)
    df['time_of_day_frac'] = ((df['time_seconds'] - topen)
                               / (tclose - topen)).clip(0, 1)

    df['is_buy'] = (df['Side'] == 1).astype(int)

    # Per-client rolling features (computed inside groups to prevent leakage)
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

    # Binary adversity labels per horizon
    for t in TAUS:
        pnl = df['Side'] * df['Volume'] * (df[f'M{t}'] - df['Trade Price'])
        df[f'adverse_{t}'] = (pnl < 0).astype(int)

    # Chronological 60/20/20 split by date
    dates  = sorted(df['Date'].unique())
    n      = len(dates)
    tr_end = dates[int(n * 0.6) - 1]
    va_end = dates[int(n * 0.8) - 1]

    _splits['train'] = df[df['Date'] <= tr_end].copy()
    _splits['val']   = df[(df['Date'] > tr_end) & (df['Date'] <= va_end)].copy()
    _splits['test']  = df[df['Date'] > va_end].copy()

    return df


def train_models() -> None:
    """Train one LightGBM binary classifier per horizon. Populates _models global."""
    global _models

    X_tr = _splits['train'][FEATURE_COLS]
    X_va = _splits['val'][FEATURE_COLS]

    params = dict(
        objective='binary',
        metric='binary_logloss',
        num_leaves=63,
        learning_rate=0.05,
        n_estimators=500,
        min_child_samples=50,
        subsample=0.8,
        colsample_bytree=0.8,
        reg_alpha=0.1,
        reg_lambda=0.1,
        random_state=42,
        n_jobs=-1,
        verbose=-1,
    )

    for tau in TAUS:
        m = lgb.LGBMClassifier(**params)
        m.fit(
            X_tr, _splits['train'][f'adverse_{tau}'],
            eval_set=[(X_va, _splits['val'][f'adverse_{tau}'])],
            callbacks=[lgb.early_stopping(50, verbose=False)],
        )
        _models[tau] = m


def predict_adversity(features: pd.Series, tau: int) -> float:
    """
    Returns:
        Probability in [0, 1] that the trade is adverse at the given horizon.

    Args:
        features: pd.Series (or single-row DataFrame) with FEATURE_COLS columns.
        tau: horizon in {5, 10, 15, 20, 25, 30}.
    """
    if isinstance(features, pd.Series):
        X = features[FEATURE_COLS].values.reshape(1, -1)
    else:
        X = features[FEATURE_COLS].values.reshape(1, -1)
    return float(_models[tau].predict_proba(X)[0, 1])


def compute_metrics() -> pd.DataFrame:
    """
    Returns:
        DataFrame with columns [accuracy, precision, recall, log_loss]
        and rows [train, validation, test].
        Each metric is the macro-average across all tau horizons.
    """
    rows = {}
    for split_name in ['train', 'val', 'test']:
        df = _splits[split_name]
        X  = df[FEATURE_COLS]
        accs, precs, recs, lls = [], [], [], []
        for tau in TAUS:
            y_true = df[f'adverse_{tau}'].values
            y_prob = _models[tau].predict_proba(X)[:, 1]
            y_pred = (y_prob >= 0.5).astype(int)
            accs.append(accuracy_score(y_true, y_pred))
            precs.append(precision_score(y_true, y_pred, zero_division=0))
            recs.append(recall_score(y_true, y_pred, zero_division=0))
            lls.append(log_loss(y_true, y_prob))
        label = 'validation' if split_name == 'val' else split_name
        rows[label] = {
            'accuracy' : round(np.mean(accs),  4),
            'precision': round(np.mean(precs), 4),
            'recall'   : round(np.mean(recs),  4),
            'log_loss' : round(np.mean(lls),   4),
        }
    return pd.DataFrame(rows).T.rename_axis('split')


if __name__ == '__main__':
    load_and_engineer(DATA_PATH)
    train_models()

    metrics = compute_metrics()
    metrics.to_csv('task3_results.csv')
    print("Saved: task3_results.csv")
    print(metrics.to_string())
