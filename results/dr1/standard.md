# AS2W-DR-1 / standard

Model SHA256 `a36f70661958bf3f3755751cb4cebb21271e1fb49c46dc3b186d4c350a6f5b74`

**Quality score 63.80 / 100**

|Split|Seeds|Runs|Task met|Tilt stops|Seed mean|SD|Worst|95% bootstrap CI of mean|
|---|---:|---:|---:|---:|---:|---:|---:|---|
|search|2|48|33|12|63.87|1.17|62.70|[62.70, 65.04]|
|quality|5|120|83|30|64.11|1.24|62.56|[63.08, 65.12]|
|stress|2|48|33|12|63.70|1.29|62.42|[62.42, 64.99]|

Quality median 65.07, bottom 20% 62.56. Lowest seed 220001, highest seed 220004.

Baseline `1bda23a21beb179b3a28e1770e628b147499a34728cf5be2cecead9548f9f8de`
Baseline score 54.18 / 100. Score change +9.62. Paired seed mean change +9.44, 95% CI [7.96, 10.32]. Wins/ties/losses 5/0/0.

### Paired quality changes by case

|Case|Mean score Δ|Tasks Δ|Tilt stops Δ|
|---|---:|---:|---:|
|mixed|+0.01|+0|+0|
|stop|+0.00|+0|+0|
|grade10|+0.00|+0|+0|
|grade-10|-1.94|+0|+0|
|block6|+0.13|+0|+0|
|up16|-0.38|+0|+0|
|down|+85.28|+15|-15|
|angle|-7.56|-1|+2|

## Quality matrix · mean score / task count / tilt count

|Case|μ=0.45|μ=0.75|μ=1.0|
|---|---|---|---|
|mixed|91.5 / 5 / 0|91.8 / 5 / 0|91.8 / 5 / 0|
|stop|94.4 / 5 / 0|94.2 / 5 / 0|94.2 / 5 / 0|
|grade10|0.0 / 0 / 5|0.0 / 0 / 5|0.0 / 0 / 5|
|grade-10|85.8 / 5 / 0|87.4 / 5 / 0|88.0 / 5 / 0|
|block6|32.7 / 0 / 0|95.2 / 5 / 0|95.3 / 5 / 0|
|up16|59.7 / 3 / 0|90.6 / 5 / 0|90.3 / 5 / 0|
|down|86.4 / 5 / 0|85.6 / 5 / 0|83.9 / 5 / 0|
|angle|0.0 / 0 / 5|0.0 / 0 / 5|0.0 / 0 / 5|

## Seed ledger · lowest first within split

|Split|Seed|Mean|Task met|Tilt stops|
|---|---:|---:|---:|---:|
|search|110001|62.70|16|6|
|search|110000|65.04|17|6|
|quality|220001|62.56|16|6|
|quality|220000|62.64|16|6|
|quality|220002|65.07|17|6|
|quality|220003|65.10|17|6|
|quality|220004|65.19|17|6|
|stress|330001|62.42|16|6|
|stress|330000|64.99|17|6|

## Search failures · replay keys

|Seed|Case|μ|Score|Tilt stop|
|---|---|---:|---:|---|
|110000|angle|0.45|0.00|True|
|110000|angle|0.75|0.00|True|
|110000|angle|1.0|0.00|True|
|110000|grade10|0.45|0.00|True|
|110000|grade10|0.75|0.00|True|
|110000|grade10|1.0|0.00|True|
|110001|angle|0.45|0.00|True|
|110001|angle|0.75|0.00|True|
|110001|angle|1.0|0.00|True|
|110001|grade10|0.45|0.00|True|
|110001|grade10|0.75|0.00|True|
|110001|grade10|1.0|0.00|True|
|110001|up16|0.45|24.69|False|
|110000|block6|0.45|32.51|False|
|110001|block6|0.45|33.12|False|
