# cohort-lab

Customer retention and lifetime-value analysis for a small business, from a plain orders export.
It answers three questions: who comes back, how much customers are worth, and who is slipping away.

- **Cohorts:** monthly or weekly acquisition cohorts, logo and revenue retention matrices, net and gross revenue retention.
- **Survival:** Kaplan-Meier curves with Greenwood confidence bands, overall and per channel.
- **RFM:** recency, frequency and monetary quintile scores with named segments and the rules shown.
- **Probabilistic models:** BG/NBD for purchase counts and P(alive), Gamma-Gamma for spend, discounted CLV.
- **Validation:** calibration/holdout split, the standard predicted-vs-actual plot by frequency, a naive baseline.
- **Churn-risk worklist:** high-value customers who have probably gone quiet, with a plain explanation for each.
- **Report:** one self-contained HTML file, every chart inline SVG, no external scripts or fonts.

The models are written from the papers on numpy alone: log-gamma, the hypergeometric series and the Nelder-Mead
optimizer are all in this repo. scipy is an optional extra, never required.

![cohort-lab report, overview](docs/report-overview.png)

![cohort-lab report, churn-risk worklist](docs/report-churn.png)

## Install

```bash
pip install -e .            # numpy is the only dependency
pip install -e ".[dev]"     # adds pytest and ruff
pip install -e ".[scipy]"   # optional: lets you pass --method scipy
```

Python 3.11 or newer.

## Usage

```bash
# make a synthetic orders file (true parameters are saved next to it)
cohort-lab generate --customers 3000 --seed 42 --out data/orders.csv

# everything at once: tables plus out/report.html
cohort-lab report data/orders.csv --out out --truth data/orders.truth.json

# or one piece at a time
cohort-lab cohorts  data/orders.csv --period week
cohort-lab rfm      data/orders.csv
cohort-lab fit      data/orders.csv
cohort-lab predict  data/orders.csv --horizon-months 12 --annual-discount 0.1
cohort-lab validate data/orders.csv --holdout-days 182
```

`python -m cohort_lab ...` works the same way.

### Input

A CSV with one row per order (or order line). Columns are found by name:

| Field | Required | Recognised names (case and punctuation ignored) |
|---|---|---|
| customer | yes | customer_id, customer, cust_id, client_id, user_id, buyer_id, email, ... |
| date | yes | order_date, date, purchase_date, transaction_date, created_at, timestamp, ... |
| amount | yes | amount, total, order_total, revenue, sales, value, price, ... |
| channel | no | channel, source, sales_channel, utm_source, platform |
| order id | no | order_id, transaction_id, invoice_id, order_number |

Override detection with `--map customer_id=Buyer,order_date=Placed,amount=Gross`. Dates may be ISO dates or
datetimes, `MM/DD/YYYY`, `YYYY/MM/DD` or `DD.MM.YYYY`; pass `--date-format` for anything else. Amounts may carry
currency symbols, thousands separators, or accounting-style parentheses for negatives.

### Cleaning rules

1. Rows with a blank customer, a bad date or a bad amount are dropped and counted.
2. Exact duplicate rows are dropped: same (order id, amount) when an order id exists, otherwise same
   (customer, date, amount, channel). Two genuinely identical orders on one day without an order id will be merged;
   that is the price of deduping without an id.
3. All positive rows for a customer on one day become one transaction (the unit BG/NBD counts).
4. A refund (negative amount) is netted against the same customer's latest purchase day on or before the refund
   date. If that wipes the day out, it stops counting as a purchase. Refunds with no earlier purchase are dropped and
   counted.

Every count lands in `cleaning.json`.

### Outputs

| File | Contents |
|---|---|
| `report.html` | the full report (views: overview, cohorts, survival, RFM, models, CLV, churn risk) |
| `cohorts.csv` | cohort, age, cohort size, active customers, revenue, logo and revenue retention |
| `nrr.json` | NRR, GRR and the windows used |
| `survival.csv` | Kaplan-Meier table per group: time, at risk, events, censored, S(t), SE, bounds |
| `rfm.csv`, `rfm_segments.csv` | per-customer scores and segment; segment counts with their rules |
| `params.json` | BG/NBD and Gamma-Gamma estimates, standard errors, independence check, cross-check status |
| `predictions.csv` | per customer: frequency, recency, T, P(alive), expected purchases, expected spend, CLV |
| `churn_risk.csv` | the worklist with a one-line reason per customer |
| `validation.json`, `calibration_by_frequency.csv` | holdout results against the naive baseline |

## The models, in plain words

Time is measured in weeks by default (`--unit-days`). For each customer, `x` is the number of repeat purchase days
(purchases after the first), `t_x` is the time from first to last purchase, and `T` is the time from first purchase
to the end of the data.

### BG/NBD (Fader, Hardie and Lee, 2005)

While a customer is active they buy at their own steady rate `lambda`. After each repeat purchase they may leave for
good, with their own probability `p`. Nobody tells you when they leave. Across customers, rates follow a gamma
distribution (shape `r`, rate `alpha`) and leave-probabilities follow a beta distribution (`a`, `b`).

Likelihood for one customer, maximised over `r, alpha, a, b`:

```
L = B(a, b+x)/B(a, b) * G(r+x) alpha^r / (G(r) (alpha+T)^(r+x))
  + [x > 0] * B(a+1, b+x-1)/B(a, b) * G(r+x) alpha^r / (G(r) (alpha+t_x)^(r+x))
```

Probability the customer is still active:

```
P(alive) = 1 / (1 + [x > 0] * a/(b+x-1) * ((alpha+T)/(alpha+t_x))^(r+x))
```

A customer with no repeat purchase gets P(alive) = 1. That is a known quirk of BG/NBD (it assumes nobody leaves
before buying a second time), so one-time buyers never show up on the churn list.

Expected purchases in the next `t` weeks (2F1 is the Gauss hypergeometric function):

```
E[Y(t)] = (a+b+x-1)/(a-1) * [1 - ((alpha+T)/(alpha+T+t))^(r+x) * 2F1(r+x, b+x; a+b+x-1; t/(alpha+T+t))] * P(alive)
```

### Gamma-Gamma spend (Fader, Hardie and Lee, 2005; Fader and Hardie, 2013)

Each purchase value is gamma distributed around a customer's own average; those averages vary across customers by
another gamma distribution (`p`, `q`, `gamma`). The model's key assumption is that how much someone spends per order
has nothing to do with how often they buy. cohort-lab checks this with Pearson and Spearman correlations between
`x` and mean spend `m` for repeat buyers and prints a verdict.

```
E[spend | x, m] = (gamma + m x) p / (p x + q - 1)
```

This blends the population average `p gamma / (q - 1)` with the customer's own average; the more they have bought,
the more their own average counts.

### CLV

```
CLV = margin * E[spend] * sum_{k=1..H} (E[Y(k months)] - E[Y(k-1 months)]) / (1 + d)^k
d   = (1 + annual discount rate)^(1/12) - 1
```

Defaults: 12 months, 10% a year, margin 1 (revenue, not profit).

### Kaplan-Meier survival

Non-contractual customers never cancel, so lapse needs a rule: a customer counts as lapsed if they have not bought
for more than `--inactivity-days` (default 120). Their active life is first to last purchase. Customers who bought
more recently are censored.

```
S(t)      = prod_{t_i <= t} (1 - d_i / n_i)
Var[S(t)] = S(t)^2 * sum_{t_i <= t} d_i / (n_i (n_i - d_i))       Greenwood
```

The 95% band uses the log(-log S) transform so it stays inside [0, 1]; `ci="plain"` is available in the API.

### RFM

Recency (days since last purchase, fewer is better), frequency (purchase days) and monetary (net revenue) are each
scored 1 to 5 as `1 + floor(5 * share of customers with a strictly worse value)`. Equal values always share a score.
Segments come from the first matching rule (FM = mean of the F and M scores):

| Segment | Rule |
|---|---|
| Champions | R >= 4 and FM >= 4 |
| Can't lose them | R = 1 and FM >= 4 |
| At risk | R <= 2 and FM >= 3 |
| Loyal | R >= 3 and FM >= 3 |
| New customers | R = 5 and F = 1 |
| Promising | R = 4 and F = 1 |
| Potential loyalists | R >= 4 (rest) |
| About to sleep | R = 3 and FM < 3 |
| Hibernating | R = 2 and FM < 3 |
| Lost | R = 1 and FM < 3 |

### NRR

For a shop without subscriptions: take customers who bought in the prior window, and divide what they spent in the
current window by what they spent in the prior one. GRR caps each customer at their prior spend, so it shows loss
without expansion. Default windows are 365 days; with less than two years of history the windows shrink and the
output says so.

### Validation

The model is refit on data before the last `--holdout-days` (default 182) and asked how many purchases each customer
will make in the holdout. Results are compared per frequency bucket and in aggregate against a naive baseline in which
each customer keeps repeating at their historical rate `x / T` and spending their historical average. If `lifetimes`
or `pymc-marketing` is installed, `report` also refits with them and records the parameter differences; otherwise
`params.json` says the cross-check was not run.

## Evaluation

`python eval/run_eval.py` regenerates `eval/results.md`, `eval/results.json` and the block below.

The data is synthetic, and one author wrote both the simulator and the models. These numbers show the code recovers
what it should when the model is true, and what goes wrong when it is not. They say nothing about how well BG/NBD
fits any real business.

<!-- EVAL:START -->
Synthetic data, 4,000 customers per run, 104 weeks, holdout = last 182 days. True parameters: r=0.75, alpha=8.0, a=0.8, b=2.5, p=6.0, q=4.0, gamma=15.0.

**Parameter recovery** (mean absolute relative error across runs):

| Mode | Runs | r | alpha | a | b | p | q | gamma | mean spend | mean rate |
|---|---|---|---|---|---|---|---|---|---|---|
| standard | 5 | 2.7% | 4.4% | 4.5% | 5.1% | 7.3% | 4.0% | 11.0% | 1.4% | 1.9% |
| seasonal | 3 | 7.4% | 10.6% | 27.1% | 18.8% | 5.1% | 5.2% | 13.9% | 1.2% | 3.1% |
| correlated | 3 | 3.3% | 7.9% | 14.7% | 19.2% | 76.4% | 27.2% | 213.4% | 16.1% | 4.3% |

**Holdout: predicted vs actual repeat purchases and revenue** (aggregate error, mean across runs; naive = each customer repeats at their historical rate):

| Mode | Purchases: model error | Purchases: naive error | Bucket MAE model / naive | Per-customer MAE model / naive | Revenue: model error | Revenue: naive error |
|---|---|---|---|---|---|---|
| standard | -1.5% (mean abs 2.3%) | +64.3% | 0.128 / 1.461 | 0.884 / 1.368 | -2.3% | +64.6% |
| seasonal | -42.1% (mean abs 42.1%) | +4.5% | 0.793 / 0.847 | 1.015 / 1.294 | -41.6% | +5.9% |
| correlated | +0.8% (mean abs 3.8%) | +65.5% | 0.103 / 1.491 | 0.867 / 1.345 | +7.4% | +95.5% |

**Assumption checks:**

| Mode | Spend vs frequency (Pearson / Spearman) | Verdict | P(alive) Brier | Brier of a constant guess | Mean P(alive) vs true share alive |
|---|---|---|---|---|---|
| standard | +0.009 / +0.058 | ok | 0.161 | 0.248 | 0.460 vs 0.460 |
| seasonal | +0.024 / +0.072 | ok | 0.169 | 0.248 | 0.524 vs 0.453 |
| correlated | +0.243 / +0.335 | violated | 0.163 | 0.249 | 0.462 vs 0.463 |
<!-- EVAL:END -->

What it shows:

- When the data follows the model, BG/NBD lands within a few percent of actual holdout purchases while the naive
  baseline overshoots by about 65%, because it never lets anyone leave.
- **Seasonality breaks it badly.** The calibration period ends after the seasonal trough and the holdout covers the
  peak, so customers who went quiet in the trough look lapsed and BG/NBD under-predicts by about 40%. The naive
  baseline lands closer in aggregate only because two of its errors cancel. Full detail in
  [eval/results.md](eval/results.md).
- **Correlated spend is caught.** The independence check returns "violated" in every correlated run; purchase
  forecasts are unaffected, the spend parameters and revenue forecast are not.

Cross-checks against `lifetimes` and `pymc-marketing` were not run for these numbers (neither is installed in the
environment that produced them).

## Limits

- **Non-contractual setting only.** BG/NBD and Gamma-Gamma assume customers can buy at any time and leave silently.
  Subscriptions, contracts and memberships need different models.
- **No covariates.** Channel, price, discounts or marketing do not enter the models; channel is only used to split
  survival curves.
- **Constant rates.** Seasonality violates BG/NBD; see the seasonal results above for how badly.
- **Validated on synthetic data only.** No real dataset was used.
- **Not financial advice.** CLV and churn numbers are estimates for prioritising attention, not valuations.
- Simulations and tests are kept to a few thousand customers so they run on a small machine.

## References

- Fader, P. S., Hardie, B. G. S., and Lee, K. L. (2005). "Counting Your Customers" the Easy Way: An Alternative to
  the Pareto/NBD Model. *Marketing Science*, 24(2), 275-284.
- Fader, P. S., Hardie, B. G. S., and Lee, K. L. (2005). RFM and CLV: Using Iso-Value Curves for Customer Base
  Analysis. *Journal of Marketing Research*, 42(4), 415-430.
- Fader, P. S., and Hardie, B. G. S. (2013). The Gamma-Gamma Model of Monetary Value. Technical note.
- Kaplan, E. L., and Meier, P. (1958). Nonparametric Estimation from Incomplete Observations. *Journal of the
  American Statistical Association*, 53(282), 457-481.
- Greenwood, M. (1926). The Natural Duration of Cancer. *Reports on Public Health and Medical Subjects*, 33.

## Related projects

- [survey-stats](https://github.com/chasebuilds/survey-stats): survey cleaning and weighted crosstabs with significance letters
- [ab-stats](https://github.com/chasebuilds/ab-stats): A/B test analyzer with SRM gate, CUPED and sequential looks
- [churn-lab](https://github.com/chasebuilds/churn-lab): churn scoring with from-scratch models, calibration and leakage checks

## License

MIT, see [LICENSE](LICENSE).
