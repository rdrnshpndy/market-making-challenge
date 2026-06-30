"""
Nomura Quant Challenge 5 — Task 1
Market Making: Adversity Profile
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


def adversity_profile(client: str, tau: List[int]) -> List[float]:
    """
    Parameters:
        client: Client identifier (single character or string)
        tau: List of horizons e.g. [5, 10, 15, 20, 25, 30]

    Returns:
        List of floats representing adversity percentage at each horizon.
        Adversity at horizon tau = % of trades where LP PnL(at t=tau) < 0,
        i.e. trades that move adversely against the LP.
    """
    cdata = _get_client_data(client)
    result = []
    for t in tau:
        col = f'M{t}'
        # PnL from LP perspective at horizon tau: side * V * (M_tau - TP)
        pnl = cdata['Side'] * cdata['Volume'] * (cdata[col] - cdata['Trade Price'])
        adversity_pct = (pnl < 0).mean() * 100.0
        result.append(round(adversity_pct, 4))
    return result


if __name__ == '__main__':
    data_path = 'trade_data.csv'
    _df = pd.read_csv(data_path)
    _df['Date'] = pd.to_datetime(_df['Date'])

    clients = sorted(_df['Name'].unique())
    tau_list = [5, 10, 15, 20, 25, 30]

    task1_rows = []
    for c in clients:
        adv = adversity_profile(c, tau_list)
        row = {'client': f'Client{c}'}
        for t, a in zip(tau_list, adv):
            row[f'\u03c4 = {t}'] = a
        task1_rows.append(row)

    task1_df = pd.DataFrame(task1_rows)
    task1_df.to_csv('task1_results.csv', index=False)
    print("Saved: task1_results.csv")
    print(task1_df.to_string(index=False))
