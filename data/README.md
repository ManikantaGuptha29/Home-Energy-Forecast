# Dataset and credit

**Luis Candanedo (2017).** [Appliances Energy Prediction](https://archive.ics.uci.edu/dataset/374/appliances+energy+prediction). UCI Machine Learning Repository. [DOI 10.24432/C5VC8G](https://doi.org/10.24432/C5VC8G). Licensed under [Creative Commons Attribution 4.0 International](https://creativecommons.org/licenses/by/4.0/) (CC BY 4.0).

`appliances+energy+prediction.zip` is an unchanged copy of the UCI archive found locally in Downloads. It contains `energydata_complete.csv`. The project reads the file in memory. No network connection or extraction is needed.

| File | SHA-256 for this run |
| --- | --- |
| ZIP | `2fccf354445d886e7917620b0195db1f3e3e34d5a067a93b844694a4c561255a` |
| CSV inside ZIP | `2820bf712ad0275cb18b85a05250926100d8e65ebb9f4d2d016ca91ea152a25d` |

These fingerprints identify the local inputs used for the reported run. The program checks the CSV fingerprint so repackaging the same file is harmless. If it differs, check the source and version before comparing results.

The source contains 19,735 ten-minute rows and 29 columns. The project selects `date` and `Appliances`, sorts them, checks the time grid and derives calendar features, past totals, lags, future totals, model forecasts and figures. The original archive is unchanged. Keep this credit, license link and description of changes with the data and derived materials. No endorsement by the creator or UCI is implied.

If the local copy is lost, use **Download** on the [official UCI page](https://archive.ics.uci.edu/dataset/374/appliances+energy+prediction) and place that ZIP here under the name above. From the project folder in PowerShell, an existing Downloads copy can be restored with the following command.

```powershell
Copy-Item -LiteralPath "$HOME\Downloads\appliances+energy+prediction.zip" -Destination ".\data\appliances+energy+prediction.zip"
```
