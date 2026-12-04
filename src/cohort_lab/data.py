"""Loading and cleaning an orders export.

The pipeline:
1. Read the CSV and find the customer, date, amount and (optional) channel columns,
   by name or from an explicit mapping.
2. Parse each row; rows with a blank customer, a bad date or a bad amount are dropped and counted.
3. Drop exact duplicate rows. If an order-id column exists, duplicates are rows that repeat
   (order id, amount); otherwise rows that repeat (customer, date, amount, channel).
4. Positive rows are summed per customer per day. A customer-day is one "transaction",
   which is the unit the BG/NBD model counts.
5. Refunds (negative rows) are netted against that customer's latest purchase day on or
   before the refund date. A day refunded down to zero or below stops being a transaction.
   Refunds with no earlier purchase are dropped and counted.
"""

from __future__ import annotations

import csv
import re
from dataclasses import dataclass, field
from datetime import date, datetime
from pathlib import Path

import numpy as np

CANDIDATES = {
    "customer_id": ["customer_id", "customer", "customerid", "cust_id", "client_id", "user_id", "buyer_id", "member_id", "account_id", "email"],
    "order_date": ["order_date", "date", "orderdate", "purchase_date", "transaction_date", "created_at", "invoice_date", "timestamp", "ordered_at"],
    "amount": ["amount", "total", "order_total", "revenue", "sales", "value", "price", "net_amount", "grand_total"],
    "channel": ["channel", "source", "sales_channel", "utm_source", "platform", "acquisition_channel"],
}
ORDER_ID_CANDIDATES = ["order_id", "orderid", "transaction_id", "invoice_id", "invoice", "order_number"]
REQUIRED = ("customer_id", "order_date", "amount")
EPOCH = date(1970, 1, 1)


def _norm(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", name.strip().lower()).strip("_")


def detect_columns(header: list[str], mapping: dict[str, str] | None = None) -> dict[str, str | None]:
    """Map the logical fields to header names. An explicit mapping wins over detection."""
    mapping = dict(mapping or {})
    unknown = set(mapping) - set(CANDIDATES) - {"order_id"}
    if unknown:
        raise ValueError(f"unknown mapping keys: {sorted(unknown)}")
    normed = {_norm(h): h for h in header}
    out: dict[str, str | None] = {}
    for fld, cands in [*CANDIDATES.items(), ("order_id", ORDER_ID_CANDIDATES)]:
        if fld in mapping:
            if mapping[fld] not in header:
                raise ValueError(f"mapped column {mapping[fld]!r} for {fld} is not in the header")
            out[fld] = mapping[fld]
            continue
        hit = next((normed[c] for c in cands if c in normed), None)
        if hit is None and fld in REQUIRED:
            hit = next((orig for n, orig in normed.items() if any(c in n for c in cands[:3])), None)
        out[fld] = hit
    taken = [v for k, v in out.items() if v is not None and k != "order_id"]
    if len(taken) != len(set(taken)):
        raise ValueError(f"two fields mapped to the same column: {out}")
    missing = [f for f in REQUIRED if out[f] is None]
    if missing:
        raise ValueError(f"could not find columns for {missing}; header was {header}. Pass a mapping, e.g. --map customer_id=cust")
    return out


_DATE_FORMATS = ("%Y-%m-%d", "%m/%d/%Y", "%Y/%m/%d", "%d.%m.%Y", "%m/%d/%y")


def parse_date(text: str, fmt: str | None = None) -> int:
    """Return days since 1970-01-01. ISO dates and datetimes are tried first."""
    s = text.strip()
    if fmt:
        return (datetime.strptime(s, fmt).date() - EPOCH).days
    head = s[:10]
    try:
        return (date.fromisoformat(head) - EPOCH).days
    except ValueError:
        pass
    for f in _DATE_FORMATS:
        try:
            return (datetime.strptime(s.split(" ")[0].split("T")[0], f).date() - EPOCH).days
        except ValueError:
            continue
    raise ValueError(f"unparseable date {text!r}")


def parse_amount(text: str) -> float:
    s = text.strip().replace(",", "").replace("$", "").replace("€", "").replace("£", "")
    neg = s.startswith("(") and s.endswith(")")
    s = s.strip("()").strip()
    v = float(s)
    if not np.isfinite(v):
        raise ValueError("non-finite amount")
    return -abs(v) if neg else v


def day_to_iso(day: int) -> str:
    return str(np.datetime64(int(day), "D"))


@dataclass
class CleaningReport:
    rows_read: int = 0
    rows_bad: int = 0
    duplicates_dropped: int = 0
    zero_amount_dropped: int = 0
    refund_rows: int = 0
    refund_total: float = 0.0
    refunds_unmatched: int = 0
    days_fully_refunded: int = 0
    columns: dict = field(default_factory=dict)

    def as_dict(self) -> dict:
        return {k: (round(v, 2) if isinstance(v, float) else v) for k, v in self.__dict__.items()}


@dataclass
class Transactions:
    """Day-level purchase transactions after cleaning.

    ids[cust[i]] is the customer of transaction i; day is days since 1970-01-01;
    amount is the net amount after refunds (always > 0).
    """

    ids: np.ndarray
    cust: np.ndarray
    day: np.ndarray
    amount: np.ndarray
    channel: np.ndarray | None
    report: CleaningReport

    @property
    def n_customers(self) -> int:
        return len(self.ids)

    @property
    def end_day(self) -> int:
        """Default analysis end: the day after the last transaction (exclusive bound)."""
        return int(self.day.max()) + 1

    def before(self, end_day: int) -> Transactions:
        keep = self.day < end_day
        return Transactions(self.ids, self.cust[keep], self.day[keep], self.amount[keep], self.channel, self.report)


def from_records(customer, day, amount, channel=None, order_id=None, report: CleaningReport | None = None) -> Transactions:
    """Clean parsed order rows (arrays) into day-level transactions."""
    rep = report or CleaningReport(rows_read=len(customer))
    customer = np.asarray(customer, dtype=str)
    day = np.asarray(day, dtype=np.int64)
    amount = np.asarray(amount, dtype=float)
    chan = None if channel is None else np.asarray(channel, dtype=str)

    # 1. exact duplicates
    if order_id is not None:
        keys = [np.asarray(order_id, dtype=str), np.char.mod("%.4f", amount)]
    else:
        keys = [customer, day.astype(str), np.char.mod("%.4f", amount)] + ([chan] if chan is not None else [])
    joined = keys[0].astype(object)
    for k in keys[1:]:
        joined = joined + "\x1f" + k.astype(object)
    _, first_idx = np.unique(joined.astype(str), return_index=True)
    keep = np.zeros(len(customer), bool)
    keep[first_idx] = True
    rep.duplicates_dropped += int((~keep).sum())
    customer, day, amount = customer[keep], day[keep], amount[keep]
    chan = chan[keep] if chan is not None else None

    zero = amount == 0
    rep.zero_amount_dropped += int(zero.sum())
    customer, day, amount = customer[~zero], day[~zero], amount[~zero]
    chan = chan[~zero] if chan is not None else None

    ids, code = np.unique(customer, return_inverse=True)
    pos = amount > 0
    # 2. sum positive rows per customer-day
    key = code[pos].astype(np.int64) * 10_000_000 + day[pos]
    ukey, inv = np.unique(key, return_inverse=True)
    net = np.bincount(inv, weights=amount[pos], minlength=len(ukey))

    # 3. refunds netted against the latest purchase day on or before the refund
    neg = ~pos
    rep.refund_rows += int(neg.sum())
    rep.refund_total += float(-amount[neg].sum())
    if neg.any():
        rkey = code[neg].astype(np.int64) * 10_000_000 + day[neg]
        idx = np.searchsorted(ukey, rkey, side="right") - 1
        ok = (idx >= 0) & (ukey[np.clip(idx, 0, None)] // 10_000_000 == code[neg])
        rep.refunds_unmatched += int((~ok).sum())
        np.add.at(net, idx[ok], amount[neg][ok])
    alive = net > 1e-9
    rep.days_fully_refunded += int((~alive).sum())
    ukey, net = ukey[alive], net[alive]
    t_cust = (ukey // 10_000_000).astype(np.int64)
    t_day = (ukey % 10_000_000).astype(np.int64)

    # customers who only ever had refunds disappear; re-code to keep ids compact
    present, t_cust = np.unique(t_cust, return_inverse=True)
    ids_out = ids[present]
    cust_channel = None
    if chan is not None:
        # channel of each customer's first order row
        order = np.lexsort((day, code))
        first_rows = order[np.unique(code[order], return_index=True)[1]]
        by_code = np.empty(len(ids), dtype=chan.dtype)
        by_code[code[first_rows]] = chan[first_rows]
        cust_channel = by_code[present]
    return Transactions(ids_out, t_cust.astype(np.int64), t_day, net, cust_channel, rep)


def load_orders(
    path: str | Path,
    mapping: dict[str, str] | None = None,
    date_format: str | None = None,
) -> Transactions:
    """Read an orders CSV and return cleaned day-level transactions."""
    path = Path(path)
    with path.open(newline="", encoding="utf-8-sig") as fh:
        reader = csv.DictReader(fh)
        header = reader.fieldnames or []
        cols = detect_columns(list(header), mapping)
        rep = CleaningReport(columns={k: v for k, v in cols.items() if v})
        cs, ds, amts, chs, oids = [], [], [], [], []
        for row in reader:
            rep.rows_read += 1
            try:
                c = (row.get(cols["customer_id"]) or "").strip()
                if not c:
                    raise ValueError("blank customer")
                d = parse_date(row.get(cols["order_date"]) or "", date_format)
                a = parse_amount(row.get(cols["amount"]) or "")
            except (ValueError, TypeError):
                rep.rows_bad += 1
                continue
            cs.append(c)
            ds.append(d)
            amts.append(a)
            if cols["channel"]:
                chs.append((row.get(cols["channel"]) or "").strip() or "unknown")
            if cols["order_id"]:
                oids.append((row.get(cols["order_id"]) or "").strip())
    if not cs:
        raise ValueError("no usable rows in the file")
    return from_records(cs, ds, amts, chs if cols["channel"] else None, oids if cols["order_id"] else None, rep)


@dataclass
class Summary:
    """Per-customer recency/frequency summary in model time units (default weeks).

    x: repeat transactions (transactions after the first); t_x: time of last transaction
    after the first; T: time from first transaction to the end of the window;
    m: mean net value of repeat transactions (0 when x == 0).
    """

    ids: np.ndarray
    codes: np.ndarray
    x: np.ndarray
    t_x: np.ndarray
    T: np.ndarray
    m: np.ndarray
    first_day: np.ndarray
    last_day: np.ndarray
    n_tx: np.ndarray
    revenue: np.ndarray
    first_amount: np.ndarray
    end_day: int
    unit_days: float


def summarize(tx: Transactions, end_day: int | None = None, unit_days: float = 7.0) -> Summary:
    """Build the (x, t_x, T, m) summary from transactions strictly before end_day."""
    end_day = tx.end_day if end_day is None else int(end_day)
    sub = tx.before(end_day)
    if len(sub.day) == 0:
        raise ValueError("no transactions before the end day")
    order = np.lexsort((sub.day, sub.cust))
    c, d, a = sub.cust[order], sub.day[order], sub.amount[order]
    codes, start, counts = np.unique(c, return_index=True, return_counts=True)
    last_idx = start + counts - 1
    first_day, last_day = d[start], d[last_idx]
    revenue = np.add.reduceat(a, start)
    first_amount = a[start]
    x = counts - 1
    with np.errstate(invalid="ignore", divide="ignore"):
        m = np.where(x > 0, (revenue - first_amount) / np.maximum(x, 1), 0.0)
    return Summary(
        ids=tx.ids[codes],
        codes=codes,
        x=x.astype(float),
        t_x=(last_day - first_day) / unit_days,
        T=(end_day - first_day) / unit_days,
        m=m,
        first_day=first_day,
        last_day=last_day,
        n_tx=counts,
        revenue=revenue,
        first_amount=first_amount,
        end_day=end_day,
        unit_days=unit_days,
    )
