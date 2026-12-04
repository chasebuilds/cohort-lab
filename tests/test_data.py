import numpy as np
import pytest

from cohort_lab.data import detect_columns, from_records, load_orders, parse_amount, parse_date, summarize

D0 = parse_date("2024-01-01")


def test_detect_columns_aliases_and_mapping():
    cols = detect_columns(["Client ID", "Created At", "Order Total", "Source"])
    assert cols["customer_id"] == "Client ID" and cols["order_date"] == "Created At"
    assert cols["amount"] == "Order Total" and cols["channel"] == "Source"
    cols = detect_columns(["who", "when", "how_much"], {"customer_id": "who", "order_date": "when", "amount": "how_much"})
    assert cols["channel"] is None
    with pytest.raises(ValueError):
        detect_columns(["who", "when", "how_much"])
    with pytest.raises(ValueError):
        detect_columns(["a", "b"], {"customer_id": "zzz"})


def test_parse_helpers():
    assert parse_amount("$1,200.50") == 1200.5
    assert parse_amount("(12.50)") == -12.5
    assert parse_amount("-3") == -3
    assert parse_date("2024-01-02T10:00:00") == D0 + 1
    assert parse_date("01/03/2024") == D0 + 2
    assert parse_date("03.01.2024", "%d.%m.%Y") == D0 + 2
    with pytest.raises(ValueError):
        parse_date("not a date")


def test_duplicates_dropped_and_same_day_orders_merged():
    tx = from_records(
        ["a", "a", "a", "b"], [D0, D0, D0 + 5, D0], [10.0, 10.0, 7.0, 3.0], order_id=["1", "1", "2", "3"]
    )
    assert tx.report.duplicates_dropped == 1
    assert len(tx.day) == 3
    tx2 = from_records(["a", "a"], [D0, D0], [10.0, 5.0], order_id=["1", "2"])
    assert len(tx2.day) == 1 and tx2.amount[0] == 15.0
    # without an order id, exact duplicate rows are collapsed
    tx3 = from_records(["a", "a", "a"], [D0, D0, D0], [10.0, 10.0, 4.0])
    assert tx3.report.duplicates_dropped == 1 and tx3.amount[0] == 14.0


def test_refunds_net_against_latest_prior_purchase():
    tx = from_records(
        ["a", "a", "a", "a"],
        [D0, D0 + 10, D0 + 12, D0 + 30],
        [50.0, 20.0, -20.0, 40.0],
    )
    # the refund on day 12 cancels the day-10 purchase entirely
    assert tx.report.refund_rows == 1 and tx.report.days_fully_refunded == 1
    assert list(tx.day - D0) == [0, 30]
    assert tx.amount.sum() == pytest.approx(90.0)
    partial = from_records(["a", "a"], [D0, D0 + 3], [50.0, -15.0])
    assert partial.amount[0] == pytest.approx(35.0)


def test_unmatched_refund_and_refund_only_customer():
    tx = from_records(["a", "b", "b"], [D0 + 5, D0, D0 + 1], [-10.0, 20.0, -20.0])
    assert tx.report.refunds_unmatched == 1
    assert tx.n_customers == 0 or "a" not in tx.ids.tolist()
    assert len(tx.day) == 0


def test_summary_values():
    tx = from_records(["a", "a", "a", "b"], [D0, D0 + 7, D0 + 21, D0 + 14], [10.0, 20.0, 40.0, 5.0])
    s = summarize(tx, D0 + 28)
    i = list(s.ids).index("a")
    assert s.x[i] == 2 and s.t_x[i] == 3 and s.T[i] == 4 and s.m[i] == 30
    j = list(s.ids).index("b")
    assert s.x[j] == 0 and s.m[j] == 0 and s.T[j] == 2


def test_load_orders_end_to_end(tmp_path):
    p = tmp_path / "orders.csv"
    p.write_text(
        "Order ID,Customer,Date,Total,Channel\n"
        "1,a,2024-01-01,$10.00,web\n"
        "1,a,2024-01-01,$10.00,web\n"
        "2,a,2024-02-01,\"1,000.00\",web\n"
        "3,b,2024-01-15,5,store\n"
        "4,,2024-01-15,5,store\n"
        "5,c,garbage,5,store\n"
        "6,b,2024-01-20,(5),store\n",
        encoding="utf-8",
    )
    tx = load_orders(p)
    rep = tx.report
    assert rep.rows_read == 7 and rep.rows_bad == 2 and rep.duplicates_dropped == 1 and rep.refund_rows == 1
    assert tx.ids.tolist() == ["a"]
    assert np.isclose(tx.amount.sum(), 1010.0)
    assert tx.channel.tolist() == ["web"]
