# Manhattan Real Estate Analysis

**What drives the price of a home in Manhattan, and how well can public records predict it?**

This project takes a year of property sales published by New York City, works out which of the
27,395 records are real home sales, and uses them to explain and predict prices.

**[Read the full report](REPORT.md)** · [Open the notebook](Manhattan%20Real%20Estate%20Analysis.ipynb) · [See the code](src/manhattan_analysis.py)

![Median home price by neighborhood](visualizations/neighborhood_prices.png)

## Key results

| | |
|---|---|
| **28% of records had no real price** | 7,593 rows list a $0 sale. Counting them as prices would pull the median sale price down from $780,000 to $450,000. |
| **14,756 clean home sales** | Worth $22.0 billion in total, with a median price of $845,000. |
| **Location sets the price** | The median home in SoHo ($2.5M) costs almost nine times as much as in Inwood ($289K). |
| **30% typical prediction error** | On 4,775 later sales the model had never seen, against 41% for simply using the neighborhood's median price. |
| **The building matters most** | Earlier sales in the same building are the model's strongest input by far. |

## How it works

1. **Clean.** Turns placeholder zeros into missing values, removes duplicates and keeps only single homes sold at a market price.
2. **Explore.** Compares prices by neighborhood, home type and month.
3. **Create features.** Reads the floor from apartment numbers (`12C` is floor 12), calculates building age and learns from earlier sales in the same building.
4. **Predict.** Compares a simple baseline, linear regression and random forests. Models train on sales before May 2013 and are tested on the months after.
5. **Segment.** Groups neighborhoods with K-means and checks whether the groups improve predictions.

![Model comparison](visualizations/model_comparison.png)

## Run it

You need Python 3.11 or newer. The data is included, and the analysis takes under a minute.

```bash
git clone https://github.com/ChitraVKumar/Manhattan-Real-Estate-Analysis.git
cd Manhattan-Real-Estate-Analysis
pip install -r requirements.txt

python src/manhattan_analysis.py   # rebuilds every chart and reports/metrics.json
python -m pytest                   # checks the cleaning rules
```

## What is in the repository

| Path | Contents |
|---|---|
| `REPORT.md` | Findings, method and limits |
| `Manhattan Real Estate Analysis.ipynb` | The analysis step by step, with outputs |
| `src/manhattan_analysis.py` | Cleaning, models and charts |
| `tests/` | Tests for the cleaning rules and model inputs |
| `data/` | The city's sales file and [where it came from](data/README.md) |
| `reports/metrics.json` | Every figure quoted here, written by the script |
| `visualizations/` | Charts, written by the script |

## Skills shown

- **Data analysis:** auditing a messy public dataset, testing assumptions, explaining results
- **Python:** pandas, NumPy, scikit-learn pipelines, Matplotlib, pytest
- **Machine learning:** feature engineering, time-based testing, cross-validation, K-means

## Data

NYC Department of Finance rolling sales, August 2012 to August 2013. An earlier version of this
page showed charts drawn from generated sample data. They have been removed, and every chart and
figure here now comes from the city's records.
