# ATM cash demand forecast: summary for Cash Management

## What we forecast

For each of 111 ATMs we forecast the cash withdrawn on each of the next 14 days (and report the first 7 days separately), using the previous days' withdrawals and the calendar (weekday, month end, bank holidays). The data are public NN5 competition data from UK ATMs (1996-03-18 to 1998-05-17, 791 days per ATM). They are old, so weekday and payday patterns may differ today; treat the numbers as a demonstration of the method, not as a promise for your network.

## How good is it?

We tested on the last 8 weeks (1998-03-23 to 1998-05-17), which were not used to choose anything. Error is measured as WAPE: the total size of the forecast mistakes divided by the total cash withdrawn (lower is better).

| Model                        | Error, days 1-7   | Error, days 1-14   | Too high (+) / too low (-)   |
|:-----------------------------|:------------------|:-------------------|:-----------------------------|
| Same weekday last week       | 25.5%             | 23.1%              | +2.6%                        |
| Same weekday, 4-week average | 22.9%             | 19.9%              | -1.2%                        |
| Holt-Winters (ETS)           | 21.1%             | 19.0%              | -0.7%                        |
| Ridge regression             | 21.6%             | 19.3%              | -1.9%                        |
| Gradient boosting            | 21.4%             | 18.2%              | +0.4%                        |

- The best model, **gradient boosting**, is wrong by **18.2%** of withdrawals on average over the two weeks, **21% less** than repeating last week's value and 8.6% less than the 4-week average (95% range 6.6% to 10.9%, from the four test windows).
- The advantage over the 4-week average is large around Christmas (38% in the festive season of the earlier test period) and modest on ordinary days (9%). The 4-week average is a strong rule and should stay in use as a fallback.
- Individual ATMs differ: the error of gradient boosting ranges from 12% to 38% across ATMs (median 19%).
- The first-week error on the test period (21.4%) is higher than the two-week error (18.2%), the opposite of what one expects. The most likely reason is that the first weeks of the test windows contain Easter week and one abnormal day (see below); with only four windows this cannot be proven.

## What it means for cash

We simulated one cash delivery per ATM per week: cash = forecast + a safety buffer taken from past forecast errors. To keep stock-outs at 5% of ATM-weeks, the gradient boosting forecast needs **21.4%** of demand as idle cash, against 34.1% for "same weekday last week" and 26.5% for the 4-week average: **37% less idle cash** than the first rule. With a 95% buffer the extra cash is about +21% of the forecast for the first week and +19% for the second. (Simplifications: weekly independent refills, no delivery lead time, observed withdrawals treated as demand; details in `docs/cash_simulation.md`.)

## Where it fails

- **Bank holidays.** Error is 33% on bank holidays and 47% on the day before one, against 17% on ordinary days. On Christmas Day 1997 the forecast was 3.5 times the actual demand; each holiday appears only 2-3 times in the data.
- **Abnormal days.** On 2 days (1997-10-17, 1998-04-24) almost every ATM withdrew far less than usual and no holiday explains it. No model can forecast this; without these days the test error would be 16.7% instead of 18.2%. The cause should be checked with the data owner.
- **Data gaps.** 1,673 values (1.9%) are missing, 890 of them on 9 days when the whole data feed failed. Missing values are filled only from earlier days, never from later ones.
- **Short test.** The final test has only 4 two-week windows, so small differences between the better models (for example gradient boosting vs Holt-Winters) are uncertain.

## Recommendation

1. Use the gradient boosting forecast plus a buffer from past errors for weekly cash orders; keep the 4-week average as fallback and cross-check.
2. Review bank-holiday weeks (Christmas, Easter and the surrounding days) by hand.
3. Run the monitoring report each week: it compares the model with the baseline over the last 28 days and checks for missing days, zero streaks and extreme values.
4. Ask the data owner about the abnormal days, and re-run this evaluation on current data from your own network before changing any process.

_All numbers in this document are produced by code from `reports/tables`; see `results_summary.md` and the technical README for method and limitations._
