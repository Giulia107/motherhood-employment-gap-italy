# The motherhood employment gap in Italy

How much do young children reduce women's employment and working hours in Italy, and do they affect men at all?
This is an econometric analysis of **22,860 adults aged 25–49** from the **Istat Labour Force Survey (Q4 2024)**, written in **Stata**, with a Python replication.

📄 **[Read the report (PDF, 8 pages)](report/Motherhood_Employment_Gap_Italy.pdf)**

![Employment by age of youngest child](output/figures/fig1_employment_by_youngest.png)

## Key findings

- **The penalty falls on mothers only.** A child aged 0–2 lowers a woman's probability of employment by **12.6 percentage points**. Holding age, education, region and family status constant, the penalty is still 4.2 points when the youngest child is 6–14, and a third child adds another 17 points. The child coefficients for men are all close to zero and not significant.
- **Mothers in work work less.** They are **9–13 pp more likely to work part-time** and work **1.4–2.6 fewer hours a week**. The estimates barely change after a Heckman correction for selection into work.
- **Education matters most.** For women with a degree, the penalty from a child under 6 is about two-thirds smaller. In the South, less-educated mothers of young children have an employment rate of only 13%.

| | |
|---|---|
| ![LPM coefficients](output/figures/fig2_lpm_coefficients.png) | ![Heterogeneity](output/figures/fig3_heterogeneity.png) |

## Methods

| Question | Model (Stata) |
|---|---|
| Does she work? | Linear probability model: `regress … [pw=w], vce(cluster household)` |
| Robustness | Weighted probit with average marginal effects: `probit` + `margins, dydx()` |
| Who is hit hardest? | Interactions of "child under 6" with tertiary education and with living in the South |
| How much does she work? | Part-time LPM and OLS on usual weekly hours |
| Selection into work | Heckman two-step: `heckman …, select() twostep`, with a grandparent in the household as exclusion restriction |

Every model uses the survey's grossing-up weights and clusters standard errors by household. Controls:
- 5-year age class
- education
- marital status, and whether she lives with a partner
- an older child at home
- citizenship
- 20 region fixed effects

## Repository structure

```
├── stata/motherhood_gap.do   # full analysis in Stata
├── python/analysis.py        # the same analysis in Python (produces every number and figure in the report)
├── report/                   # report (PDF) and its HTML source
├── output/figures/           # charts
├── output/tables/            # regression and descriptive tables (CSV)
└── data/README.md            # how to download the Istat microdata (free)
```

## How to run

1. Download the data (see [data/README.md](data/README.md)).
2. **Stata:** open Stata in the repository root and run `do stata/motherhood_gap.do`.
3. **Python:** run `pip install -r requirements.txt`, then `python python/analysis.py`.

## About this project

This project began as a two-person final project for EC360 Econometrics at John Cabot University (December 2024). The original version used a survey whose microdata are not publicly available. I later redesigned the analysis on my own around Istat's public Labour Force Survey, so that anyone can reproduce it, and extended it with selection correction and heterogeneity analysis.

**Tools:** Stata · Python (pandas, statsmodels, scipy, matplotlib)
