# Amendment 1 (written after reading COG-BCI file headers, before computing any COG-BCI feature or result)
- COG-BCI was recorded with FCz as an ordinary electrode, so its reference is not FCz. Dortmund and SWU are both FCz-referenced.
  Primary: subtract FCz from every electrode, then drop FCz, so that the frozen direction meets the reference it was learned with.
  Reported beside it: the data as recorded (FCz kept as an electrode for the models, dropped for comparison with Dortmund).
- No threshold, score or decision rule changes. The SWU half of Test 2 had been run at this point (3.55 points); it does not use this step.
