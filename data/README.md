# Data

`manhattan_sales_2012_2013.csv.gz` holds every Manhattan property sale recorded by the
**New York City Department of Finance** from 1 August 2012 to 23 August 2013:
27,395 rows and 21 columns.

| | |
|---|---|
| Original publisher | NYC Department of Finance, [Rolling Sales](https://www.nyc.gov/site/finance/property/property-rolling-sales-data.page) (file dated 30 August 2013) |
| Copy used here | `rollingsales_manhattan.xls` from the [dataset for *Doing Data Science*](https://github.com/oreillymedia/doing_data_science) (O'Reilly), because the city's page now lists newer sales |
| Changes made | Converted from Excel to compressed CSV, dropped the four title rows above the header and tidied the line breaks in two column names. No values were changed. |

The raw file is kept as published, including its $0 prices, zero build years and blank
categories. All cleaning happens in `src/manhattan_analysis.py`.

It is the same data the first version of this project read from a local `Manhattan12.csv`.
Re-running that version's cleaning steps on this file gives the same 22,798 rows,
5,030 zero prices, 3,340 zero build years and $2,109,182 mean price.
