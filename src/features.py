from __future__ import annotations

import pandas as pd


def build_model_frame(transactions: pd.DataFrame, accounts: pd.DataFrame) -> pd.DataFrame:
    # Exact duplicate account rows are harmless; conflicting ones need a person to look.
    accounts = accounts.drop_duplicates()
    conflicting_ids = accounts.loc[accounts["account_id"].duplicated(), "account_id"]
    if not conflicting_ids.empty:
        raise ValueError(
            "Accounts file has conflicting rows for account_id: "
            f"{sorted(conflicting_ids.unique().tolist())}"
        )

    df = transactions.merge(accounts, on="account_id", how="left", indicator=True)
    df["is_unknown_account"] = (df["_merge"] == "left_only").astype(int)
    df = df.drop(columns="_merge")

    df["is_large_amount"] = (df["amount_usd"] >= 1000).astype(int)
    df["login_pressure"] = pd.cut(
        df["failed_logins_24h"],
        bins=[-1, 0, 2, 100],
        labels=["none", "low", "high"]
    )

    return df
