from __future__ import annotations

from pathlib import Path

import pandas as pd

from features import build_model_frame
from risk_rules import label_risk, score_transaction


DATA_DIR = Path(__file__).resolve().parents[1] / "data"
RISK_LABEL_ORDER = ["high", "medium", "low"]


def load_inputs() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    accounts = pd.read_csv(DATA_DIR / "accounts.csv")
    transactions = pd.read_csv(DATA_DIR / "transactions.csv")
    chargebacks = pd.read_csv(DATA_DIR / "chargebacks.csv")
    return accounts, transactions, chargebacks


def score_transactions(transactions: pd.DataFrame, accounts: pd.DataFrame) -> pd.DataFrame:
    model_frame = build_model_frame(transactions, accounts)
    model_frame["risk_score"] = model_frame.apply(
        lambda row: score_transaction(row.to_dict()), axis=1
    )
    model_frame["risk_label"] = model_frame["risk_score"].apply(label_risk)
    return model_frame


def summarize_results(scored: pd.DataFrame, chargebacks: pd.DataFrame) -> pd.DataFrame:
    summary = (
        scored.groupby("risk_label", as_index=False)
        .agg(
            transactions=("transaction_id", "count"),
            total_amount_usd=("amount_usd", "sum"),
            avg_amount_usd=("amount_usd", "mean"),
        )
    )

    # A transaction can have more than one chargeback record; count it once,
    # using its largest recorded loss so dollars are not double-counted.
    loss_by_transaction = chargebacks.groupby("transaction_id", as_index=False).agg(
        loss_amount_usd=("loss_amount_usd", "max")
    )
    known_fraud = scored.merge(loss_by_transaction, on="transaction_id", how="left", indicator=True)
    known_fraud["is_chargeback"] = (known_fraud["_merge"] == "both").astype(int)
    known_fraud["loss_amount_usd"] = known_fraud["loss_amount_usd"].fillna(0)

    fraud_by_label = (
        known_fraud.groupby("risk_label", as_index=False)
        .agg(
            chargebacks=("is_chargeback", "sum"),
            fraud_loss_usd=("loss_amount_usd", "sum"),
        )
    )

    summary = summary.merge(fraud_by_label, on="risk_label", how="left")
    summary["chargeback_rate"] = summary["chargebacks"] / summary["transactions"]

    total_loss = summary["fraud_loss_usd"].sum()
    summary["share_of_fraud_loss"] = summary["fraud_loss_usd"] / total_loss if total_loss else 0.0

    # Show the riskiest group first: high, medium, low.
    summary["risk_label"] = pd.Categorical(
        summary["risk_label"], categories=RISK_LABEL_ORDER, ordered=True
    )
    summary = summary.sort_values("risk_label").reset_index(drop=True)
    summary["risk_label"] = summary["risk_label"].astype(str)
    return summary


def main() -> None:
    accounts, transactions, chargebacks = load_inputs()
    scored = score_transactions(transactions, accounts)

    unknown = scored[scored["is_unknown_account"] == 1]
    if not unknown.empty:
        print(
            f"\nWARNING: {len(unknown)} transaction(s) have an account_id not found in the "
            "accounts file. Their account history (such as prior chargebacks) is missing, "
            "so their risk may be understated.\n"
        )
        print(unknown[["transaction_id", "account_id", "amount_usd", "risk_score"]].to_string(index=False))

    unmatched = chargebacks[~chargebacks["transaction_id"].isin(scored["transaction_id"])]
    if not unmatched.empty:
        print(
            f"\nWARNING: {len(unmatched)} chargeback(s) do not match any transaction in the "
            "transactions file. Their losses "
            f"(${unmatched['loss_amount_usd'].sum():,.2f}) are NOT included in the totals below.\n"
        )
        print(unmatched[["transaction_id", "chargeback_date", "loss_amount_usd"]].to_string(index=False))

    print("\nTop 10 scored transactions\n")
    print(
        scored[
            [
                "transaction_id",
                "account_id",
                "amount_usd",
                "device_risk_score",
                "is_international",
                "velocity_24h",
                "prior_chargebacks",
                "risk_score",
                "risk_label",
            ]
        ]
        .sort_values(["risk_score", "amount_usd"], ascending=[False, False])
        .head(10)
        .to_string(index=False)
    )

    summary = summarize_results(scored, chargebacks)
    print("\nRisk summary\n")
    print(summary.to_string(index=False))
    print(f"\nTotal fraud loss: ${summary['fraud_loss_usd'].sum():,.2f}")


if __name__ == "__main__":
    main()
