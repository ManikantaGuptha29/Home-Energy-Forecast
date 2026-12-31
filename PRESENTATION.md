# Home Energy Forecast · Presentation and viva

## A four-minute demonstration

**Before class** — Follow the [Windows launch instructions](README.md#run-the-demo-on-windows). Keep [the forecast plot](artifacts/forecast.png) and [the error comparison](artifacts/errors.png) available in case you have to present from images. Set the replay to **7 May 2016 at 12:00** and turn **Show actual usage** off.

| Time | What to show | What to say |
| --- | --- | --- |
| 0:00–0:30 | The research prototype label and the meter chart | “Suppose our appliance meter has just reported the noon reading. How many watt-hours might the appliances use by 1 pm? We can test an estimate by replaying a house's recorded history.” |
| 0:30–1:15 | The two estimates | “The simplest forecast repeats the last hour, 920 Wh. Our model uses past readings and the calendar. It forecasts about 580 Wh. Neither method can see the next reading.” |
| 1:15–1:45 | Turn on the actual usage and expand the six readings | “The six readings after noon add up to 510 Wh. The model missed by about 70 Wh. The baseline missed by 410 Wh. One example alone cannot establish accuracy.” |
| 1:45–2:30 | History & method, then the validation scores | “We trained four versions on January through mid-April. We selected the lowest mean absolute error on the following three weeks. We dropped the six origins before each boundary to keep outcomes separate.” |
| 2:30–3:15 | Test results and the daily errors | “On 2,983 held-out forecasts, average absolute error fell from 193.37 to 152.00 Wh. RMSE also fell, from 374.58 to 312.73 Wh. The model was closer about six times in ten.” |
| 3:15–4:00 | Replay 26 May 2016 at 16:20 | “Here the house used 3,610 Wh. The model expected about 971 Wh. The baseline was closer. The data do not tell us which device was switched on. We would need more homes and seasons to judge how widely this works.” |

**Closing line** — “The project shows how to make and check an hour-ahead estimate with a single meter. The improvement is in forecast error. We did not measure energy savings.”

## A drawing for the board

```text
                 Forecast origin
                       |
11:10 · · · · · · · 12:00     12:10 · · · · · · · 13:00
  six readings known  |          six readings later
  sum = 920 Wh        |          sum = 510 Wh
                      +---- model estimate = 579.84 Wh
```

Ask the audience which side contains the reading at 12:00. It is on the left because the forecast is made immediately after it arrives.

## Viva questions

**Why is this supervised regression?**  
Each training example pairs information available at an origin with a measured numerical outcome. We predict a continuous energy total.

**Why use Wh instead of W?**  
Watts describe power. Each source reading already reports energy in watt-hours over ten minutes. Six readings sum to an hour's energy. Divide Wh by 1,000 for kWh.

**Why include the current reading?**  
By definition it has arrived at the origin. If the meter reports late, the features must be delayed to match what is actually available, and the resulting system needs a fresh evaluation.

**How can a negative shift be safe?**  
Only the label uses a negative shift. A six-reading sum ending at 13:00 moves to the noon row as its answer. The estimator receives a separate list of 14 inputs. A test changes every future reading and checks that earlier inputs stay identical.

**Why do we need 145 observations for 24 hours of history?**  
We use 144 ten-minute readings through the current time, plus the reading exactly 144 steps before the origin. Including both endpoints takes 145 observations.

**Why not shuffle or use a normal random split?**  
Forecasts ten minutes apart share five target observations. Shuffling can place nearly identical examples on both sides of the split and let later periods inform earlier predictions. We preserve time order and remove boundary-crossing labels.

**Why can a test input use an earlier test reading?**  
At 12:10 the meter has supplied a new value, so it is available for the 12:10 forecast. No model parameters are updated. Predicting the whole test period in advance would be a different task.

**What does boosting do?**  
The algorithm starts with a simple estimate. Each small decision tree learns a correction and contributes a fraction of it. A leaf is an endpoint in a tree. Limiting leaves controls how many distinct rules a tree can learn.

**Why choose the model with higher validation RMSE?**  
We chose MAE before opening the test period. Seven leaves and absolute-error loss gave the lowest validation MAE. If large errors matter most in a future application, choose that objective in advance and use a fresh evaluation period.

**Why compare with the previous hour?**  
Electricity usage can persist. Repeating the last hour is an inexpensive competing rule using the same available data. In this period the model's test MAE was about 21.39% lower, computed as `100 × (1 − model MAE / baseline MAE)` using unrounded scores.

**What if a timestamp is missing?**  
We insert an empty ten-minute slot, then exclude affected training windows. This prevents a lag from silently spanning the wrong amount of time. A forecast with incomplete recent history is rejected.

**What would make the results more convincing?**  
Use multiple chronological evaluation windows, independent houses, longer seasonal coverage and realistic reporting delays. Compare error during high-use periods and assess prediction intervals. New design choices need fresh held-out data.

## Credit for the final slide

Data by Luis Candanedo (2017), [Appliances Energy Prediction](https://doi.org/10.24432/C5VC8G), UCI Machine Learning Repository, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Ten-minute observations were converted into features and next-hour totals for this project. Method inspired by [scikit-learn's time-series lagged-features example](https://scikit-learn.org/stable/auto_examples/applications/plot_time_series_lagged_features.html).
