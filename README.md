# Future Buying — Retail Demand & Purchase Planning

**How much should we buy next season if last season’s sales don’t tell the whole story?**

The black boot outsold the blue one by **255 pairs**. Yet the buying plan recommends **245 more pairs in blue**. Two sizes of the blue boot ran out during peak weeks. The black boot sold much of its volume at a reduced margin.

I built Future Buying to help retail buyers challenge last season’s numbers before committing to a new order. Buyers can trace a recommendation from daily sales and availability down to **how many pairs of each size to buy, where to allocate them and when to take delivery**.

| 2026 example · online and stores | Sold | Proposed buy | What changed |
|---|---:|---:|---|
| ARC01 · Sprint FG Blue | 1,079 | **1,103** | Stockouts in sizes 42 and 43 add 24 estimated sales after rounding |
| ARC02 · Sprint FG Black | 1,334 | **858** | Weeks below the margin floor carry less weight |

*Both examples come from the running app with synthetic data. The figures illustrate a buying decision, not measured business impact.*

![Product detail with the blue boot, planning parameters and editable buying formula](docs/detail.png)

[Decision flow](#how-the-buying-decision-works) · [Missed sales](#estimating-missed-sales) · [Profitability](#adjusting-demand-for-profitability) · [Trace size 42](#trace-size-42) · [Compare products](#compare-products) · [Run locally](#run-locally)

## How the buying decision works

Start with one question for each size. **Did customers buy fewer pairs because they wanted fewer, or because they couldn’t find their size?** Then ask how much of the volume the buyer would want to repeat at the target margin.

![Online, retail and offline demand by size through margin checks, growth assumptions, delivery flows and purchasing plan export](docs/buying-workflow.webp)

The diagram follows the default online and retail formula. The retail split includes a one-unit adjustment, shown in [the size 42 calculation](#trace-size-42). Buyers can also include actual offline sales separately.

## Estimating missed sales

On **12 March 2026**, ARC01 still had **70 pairs** in central stock. A product-level stock report would have missed the problem. Sizes **42 and 43** were both sold out.

For each eligible stockout day, the app calculates the following quantity separately for each size.

> **Estimated missed units = average daily online sales over the preceding window × missed-sales multiplier**

The default window is 28 days and the multiplier is 1.0. The calculation excludes the current day. It uses available history at the start of the period and counts zero-sales days, so the estimate can decline during a prolonged stockout.

| ARC01 · 12 March | Prior 28 days | Calculation | Estimated missed pairs |
|---|---:|---|---:|
| Size 42 | 10 sold | 10 ÷ 28 × 1.0 | 0.3571 |
| Size 43 | 12 sold | 12 ÷ 28 × 1.0 | 0.4286 |
| **Both sizes** | **22 sold** | **22 ÷ 28 × 1.0** | **0.7857** |

The online margin that week was **47.83%**, above the 40% floor. Both estimates count. The app keeps fractions across days and rounds by size when building the plan. Across the year, the two sizes add **24 pairs**.

A missing stock record can also mean a reporting gap. The app checks for short gaps between in-stock snapshots before treating missing records as stockouts. The resulting quantities estimate unmet demand. They cannot establish how many customers actually walked away.

![Daily sales and stock with two periods of estimated missed sales](docs/overview.png)

## Adjusting demand for profitability

**Would you reorder every pair sold during a markdown?** In the week starting 15 June, ARC02 sold nine pairs online at a 20% margin. With a 40% floor, those nine sales contribute **4.5 units** to the plan before rounding.

> **Adjusted units = units sold × weekly margin weight**

The app calculates each channel’s margin from total margin divided by turnover for that week. The same floor answers two different questions.

| Weekly margin · 40% floor | How much of 10 observed sales counts? | Can an online stockout add demand? |
|---|---:|---|
| 10% · below one third of the floor | 0 units | No |
| 20% · half the floor | 5 units | No |
| 32% · four fifths of the floor | 8 units | No |
| 40% or higher | 10 units | Yes |

Between one third of the floor and the full floor, the weight is **weekly margin ÷ margin floor**. Below that band, the weight is zero. At or above the floor, it is one. Setting the floor to zero disables the reduction in observed sales.

For missed sales, a week without online sales inherits the decision from the most recent week with sales. Before any sales history exists, missed units stay excluded.

**What changes for the buyer?** ARC02 sold 792 pairs online and 542 in stores. After weighting each week and rounding by size, the combined proposal falls from **1,334 to 858 pairs**. A buyer planning another promotion can lower the floor and compare the two plans before committing.

## Trace size 42

For **ARC01**, size 42 sold 120 pairs online. Estimated missed demand adds 10.54 pairs, rounded to 11. The stores sold another 94 pairs. The timing of those sales determines where the next order goes.

| Step | Calculation | Pairs |
|---|---|---:|
| Online demand | 120 margin-adjusted sales + 11 missed | 131 |
| Opening retail allocation | 16 in the first 60 days + 1 transferred from later demand | 17 |
| Later retail demand | 78 from day 61 onward − 1 already allocated | 77 |
| Central allocation | 131 online + 77 reserved for the first delivery | **208** |
| Total size 42 | 208 central + 17 for stores | **225** |

The default formula moves up to one adjusted unit per size from later demand into the opening store allocation. The remaining later demand goes into the first central delivery so it can support replenishment. Each unit appears once.

![At a glance with online and retail recommendations for each size](docs/plan.png)

### When should the stock arrive?

The dashboard divides the selling window into one to six delivery periods. Buyers can change growth assumptions, adjust the delivery mix and limit the final delivery’s share. Largest-remainder rounding preserves whole-unit totals. If rounding leaves the first delivery empty, the calculation moves a unit forward from a later delivery.

![Delivery quantities and flow controls by size](docs/flows.png)

**Before placing an order**, review available stock, outstanding purchases and supplier constraints. The suggested buy is a gross demand plan. The formula does not automatically deduct stock or open orders.

## Compare products

**Multi-SKU · Qty buy by size** accepts product codes, a number of days since launch or explicit date ranges pasted from a spreadsheet. Use equal launch windows to compare products that went on sale at different times. The combined table starts with Online selected. Add Retail to reproduce the figures above. Offline event sales are available separately in batch mode.

![Batch results with channel selection and CSV export](docs/matrix.png)

**Product Pairs** groups colour variants by normalised product name. For ARC01, check the four Sprint FG colourways together before using a sibling as a reference. A name match alone cannot establish that two products have comparable demand.

![Four Sprint colourways with the selected product highlighted](docs/siblings.png)

## Run locally

Use Python 3.12 from the repository root in a fresh virtual environment.

```bash
python -m pip install -r requirements.txt
python -m streamlit run streamlit_dashboard.py
```

1. Keep the 2026 date range and select **Load product** for ARC01. Leave offline sales off, growth at zero and the margin floor at 40%.
2. In **At a glance**, check the online allocation of 1,020 and the store allocation of 83.
3. Load ARC02. Set the margin floor to zero and reload. Watch how much of the original volume returns to the plan.
4. Open **Multi-SKU** and run the four prefilled products. Use **Product Pairs** to inspect the group.

Run the checks or start the optional local API with the commands below.

```bash
python -m unittest discover -s tests
python -m uvicorn app.main:app --app-dir backend --host 127.0.0.1
```

Try `GET /api/product/ARC01/series?grain=weekly`. The API returns the underlying series and variant metrics. Interactive formula selections are applied in the dashboard.

## Explore the code

| Component | Responsibility |
|---|---|
| [Streamlit dashboard](streamlit_dashboard.py) | Product review, batch analysis, scenario controls and CSV downloads |
| [Analytics](backend/app/analytics.py) | Stock gaps, rolling velocity, margin rules and delivery splits |
| [Buying formula](backend/app/qty_buy_formula.py) | Channel selection, growth and allocation by size |
| [Service](backend/app/service.py) | Align daily inputs, aggregate metrics and distribute store allocations |
| [Product pairs](backend/app/product_pairs/name_cleaning.py) | Normalise names and remove colour terms |
| [Sample data](backend/app/db.py) · [Settings](settings.toml) | Generate local SQLite inputs for 60 SKUs, six sizes and five shops |
| [Tests](tests/test_planning.py) | Reproduce the worked examples and check allocation totals, lookups and API behaviour |

### Scope of this edition

The Streamlit workflow and buying rules come from the original application. Local SQLite queries and generated records replace live integrations. The calendar spans 2025–2026 with different launch dates. Two illustrative product images are included. Stock snapshots and purchase examples are generated separately and do not form a reconciled inventory ledger. No credentials or external database are required.
