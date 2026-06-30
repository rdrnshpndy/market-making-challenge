"""
Nomura Quant Challenge 5 — Task 2
Market Making: Client Profitability and Spread Recommendation
"""

import pandas as pd
import numpy as np
from typing import List

_df = None


def _load_data(path: str = "trade_data.csv") -> pd.DataFrame:
    global _df
    if _df is None:
        _df = pd.read_csv(path)
        _df['Date'] = pd.to_datetime(_df['Date'])
    return _df


def _get_client_data(client: str) -> pd.DataFrame:
    df = _load_data()
    return df[df['Name'] == client].copy()


def expected_pnl(client: str, tau: List[int]) -> dict:
    """
    Parameters:
        client: Client identifier
        tau: List of horizons e.g. [5, 10, 15, 20, 25, 30]

    Returns:
        Dictionary with keys:
            'per_horizon': List[float]
                Expected PnL per trade at each tau (Corollary 1, eq. 5)
            'aggregate': float
                Expected Aggregate PnL per trade (Corollary 2, eq. 6)
    """
    cdata = _get_client_data(client)
    per_horizon = []

    for t in tau:
        col = f'M{t}'
        pnl_series = cdata['Side'] * cdata['Volume'] * (cdata[col] - cdata['Trade Price'])
        per_horizon.append(round(pnl_series.mean(), 6))

    agg_cols = [f'M{t}' for t in tau]
    M_bar = cdata[agg_cols].mean(axis=1)
    agg_series = cdata['Side'] * cdata['Volume'] * (M_bar - cdata['Trade Price'])
    aggregate = round(agg_series.mean(), 6)

    return {
        'per_horizon': per_horizon,
        'aggregate': aggregate
    }


def classify_client(client: str) -> str:
    """
    Parameters:
        client: Client identifier

    Returns:
        'profitable' or 'costly'
        Based on the aggregate expected PnL (eq. 6)
    """
    result = expected_pnl(client, [5, 10, 15, 20, 25, 30])
    return 'profitable' if result['aggregate'] > 0 else 'costly'


def min_half_spread(client: str) -> float:
    """
    Parameters:
        client: Client identifier

    Returns:
        Minimum half-spread delta* (in data units) such that
        expected aggregate PnL (eq. 6) >= 0, assuming LP quotes at M0 +/- delta*.

    Derivation:
        When the LP quotes at M0 +/- delta*, the new trade price is:
            TP_new = M0 - side * delta*   (LP buys at M0-delta, sells at M0+delta)
        New Agg PnL per trade:
            side * V * (M_bar - TP_new)
            = side * V * (M_bar - M0 + side * delta*)
            = side * V * (M_bar - M0) + V * delta*
        Taking expectation:
            E[side*V*(M_bar-M0)] + delta* * E[V] >= 0
        => delta* = max(0, -E[side*V*(M_bar-M0)] / E[V])
    """
    cdata = _get_client_data(client)
    tau = [5, 10, 15, 20, 25, 30]
    agg_cols = [f'M{t}' for t in tau]
    M_bar = cdata[agg_cols].mean(axis=1)

    agg_pnl_from_mid = cdata['Side'] * cdata['Volume'] * (M_bar - cdata['M0'])
    mean_agg_pnl_m0 = agg_pnl_from_mid.mean()
    mean_volume = cdata['Volume'].mean()

    delta_star = max(0.0, -mean_agg_pnl_m0 / mean_volume)
    return round(delta_star, 6)


if __name__ == '__main__':
    data_path = 'trade_data.csv'
    _df = pd.read_csv(data_path)
    _df['Date'] = pd.to_datetime(_df['Date'])

    clients = sorted(_df['Name'].unique())
    tau_list = [5, 10, 15, 20, 25, 30]

    task2_rows = []
    for c in clients:
        ep = expected_pnl(c, tau_list)
        delta = min_half_spread(c)
        row = {'client': f'Client{c}'}
        for t, p in zip(tau_list, ep['per_horizon']):
            row[f'\u03c4 = {t}'] = round(p, 4)
        row['agg_pnl'] = round(ep['aggregate'], 4)
        row['\u03b4*'] = round(delta, 6)
        task2_rows.append(row)

    task2_df = pd.DataFrame(task2_rows)
    cols = ['client'] + [f'\u03c4 = {t}' for t in tau_list] + ['agg_pnl', '\u03b4*']
    task2_df = task2_df[cols]
    task2_df.to_csv('task2_results.csv', index=False)
    print("Saved: task2_results.csv")
    print(task2_df.to_string(index=False))
