# What drives home prices in Manhattan?

A study of every property sale recorded in Manhattan from August 2012 to August 2013.

## Summary

New York City publishes its property sales, but the file cannot be used as it comes. More than a
quarter of the records show a price of $0, and other columns also use zero to mean
"unknown". I cleaned 27,395 records down to 14,756 genuine home sales, measured what separates
expensive homes from cheap ones, and built a model that predicts prices for sales it has not seen.

- **Location dominates.** The median home sold for $2.5 million in SoHo and $289,000 in Inwood.
- **The building tells you more than the neighborhood.** Earlier sales in the same building are the strongest predictor.
- **The best model has a typical error of 30%**, compared with 41% for using the neighborhood's median price.
- **The main limit is missing data.** The file has no floor area for 98% of these homes.

## 1. Making the data usable

The file looks complete, because its number columns have no blanks. The gaps are hidden as zeros.

| Problem | Records | What I did |
|---|---|---|
| Sale price of $0 | 7,593 | Treated as missing. The city uses $0 for transfers without a cash sale, such as inheritance. |
| Year built of 0 | 6,441 | Treated as missing. Otherwise buildings appear to be 2,000 years old. |
| Exact duplicates | 1,604 | Removed. |
| Prices such as $1, $10 or $100 | 254 homes under $100,000 | Left out as transfers, not market sales. |
| One price repeated for several units | 230 homes | Left out, because the full deal price is listed on every row. |

![Records kept at each cleaning step](visualizations/data_cleaning.png)

These choices change the answer. Across all property types, the median sale price is $450,000
with the zeros counted and $780,000 without them. The $100,000 cut-off is a judgment call, so I
tested others: moving it anywhere from $10,000 to $200,000 shifts the median home price only
between $830,000 and $850,000.

## 2. What the market looked like

**Where.** The highest medians are mostly in lower Manhattan and the lowest are at the northern end of
the island. The gray
bars show the middle half of sales, and their width shows that prices also vary a lot within each
neighborhood.

![Median home price by neighborhood](visualizations/neighborhood_prices.png)

**What.** Co-ops were the most common purchase at 7,449 sales, with a median of $649,000. Condos
sold for a median of $1.18 million. Houses are rare in Manhattan: 288 sold, at a median of
$3.56 million.

![Price and number of sales by home type](visualizations/home_types.png)

**When.** Sales peaked at 1,618 in December 2012, up from 1,017 in November, then fell to 901 in
January. The federal tax on large capital gains rose on 1 January 2013, which gave some sellers a
reason to close early. This data cannot prove that was the cause.

![Home sales and median price per month](visualizations/monthly_sales.png)

## 3. Predicting prices

I trained on the 9,981 sales before May 2013 and tested on the 4,775 sales from May to August. A
random split would let the model learn from the future, so testing on later months gives a fairer
picture of real use. I chose the final model by cross-validation on the training months only.

| Model | Typical error | Within 20% of the price | R² (log price) |
|---|---|---|---|
| Neighborhood median (baseline) | 41.2% | 25.9% | 0.24 |
| Linear regression | 43.2% | 24.3% | 0.28 |
| Random forest | 33.7% | 31.3% | 0.48 |
| **Random forest + building history** | **30.3%** | **34.3%** | **0.55** |

*Typical error is the median gap between predicted and actual price, as a share of the actual price.*

Linear regression did no better than the baseline on typical error. The random forest did, because
it can combine location, floor and building age in ways a straight line cannot. Adding the
average price of earlier sales in the same building gave the last improvement.

![What the model relies on](visualizations/feature_importance.png)

**Where it works and where it does not.** The typical error is 28.0% in buildings with an earlier
sale and 39.8% in buildings the model has not seen. It also tends to guess too low for the most
expensive homes, visible in the points below the line on the right.

![Predicted and actual prices](visualizations/predicted_vs_actual.png)

## 4. Grouping neighborhoods

I grouped the 36 neighborhoods with at least 30 home sales by price, share of co-ops and building
age.

| Segment | Typical price | Co-op share | Typical build year | Neighborhoods |
|---|---|---|---|---|
| 1. Older, mixed and more expensive | $979K | 42% | 1930 | SoHo, Little Italy, Upper East Side (59-79 and 96-110), Flatiron, Greenwich Village (West and Central), Upper West Side (59-79, 79-96 and 96-116), Southbridge, Chelsea, Midtown CBD, East Village, Harlem-Upper |
| 2. Newer and mostly condos | $850K | 14% | 1988 | TriBeCa, Civic Center, Fashion, Chinatown, Midtown West, Financial, Clinton, Kips Bay, Manhattan Valley, Harlem-Central, Harlem-East |
| 3. Mostly co-ops and more affordable | $559K | 71% | 1947 | Upper East Side (79-96), Midtown East, Murray Hill, Gramercy, Alphabet City, Lower East Side, Washington Heights (Lower and Upper), Morningside Heights, Inwood |

*Each value is the median across the segment's neighborhoods.*

![Neighborhood segments](visualizations/neighborhood_segments.png)

The groups are useful for describing the market, but they are not sharply separated: the
silhouette score is about 0.32, where 1 would mean clear-cut groups. They do not help prediction
much either. Fitting a separate linear model to each segment moved the typical error only from
43.4% to 43.0%.

## 5. Limits and next steps

- **No apartment sizes.** A studio and a three-bedroom in the same building look alike to the model. Adding floor area is the change most likely to improve it.
- **One year of sales, from 2012 and 2013.** The results describe that market and not today's.
- **Not a valuation tool.** A 30% typical error is useful for comparing areas and spotting unusual records, but not for pricing one home.

## 6. How I built it

| Step | Tools |
|---|---|
| Audit and clean the city's file | pandas, NumPy |
| Read floors from apartment numbers and link sales by building | pandas, regular expressions |
| Train and compare models without leaking test prices | scikit-learn pipelines, target encoding, permutation importance |
| Group neighborhoods | K-means, silhouette score |
| Chart the results | Matplotlib |
| Check the cleaning rules | pytest |

One script, [`src/manhattan_analysis.py`](src/manhattan_analysis.py), produces every chart in this
report and writes the main figures to [`reports/metrics.json`](reports/metrics.json). The
[notebook](Manhattan%20Real%20Estate%20Analysis.ipynb) shows the same work step by step.

**Data source:** [NYC Department of Finance, Rolling Sales](https://www.nyc.gov/site/finance/property/property-rolling-sales-data.page).
See [data/README.md](data/README.md) for the exact file and copy used.
