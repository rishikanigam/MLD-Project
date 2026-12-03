# B4. NIJ codebook audit: supervision-period variables

**Source:** National Institute of Justice, *Appendix 2: Codebook for the NIJ Recidivism Forecasting Challenge*, positions 34–49. The codebook groups all 16 fields below under **Supervision Activities** and describes them as activities during the parole supervision episode.

| NIJ position | Dataset variable | Codebook definition | Codebook format / scale | When measured / release-time flag |
|---:|---|---|---|---|
| 34 | `Violations_ElectronicMonitoring` | Any violation for electronic monitoring | Dichotomous (0=no, 1=yes) | During parole supervision; **not identified as available at release** |
| 35 | `Violations_InstructionsNotFollowed` (dataset alias: `Violations_Instruction`) | Any violation for not following instructions | Dichotomous (0=no, 1=yes) | During parole supervision; **not identified as available at release** |
| 36 | `Violations_FailToReport` | Any violation for failure to report | Dichotomous (0=no, 1=yes) | During parole supervision; **not identified as available at release** |
| 37 | `Violations_MoveWithoutPermission` | Any violation for moving without permission | Dichotomous (0=no, 1=yes) | During parole supervision; **not identified as available at release** |
| 38 | `Delinquency_Reports` | Number of parole delinquency reports | Scale 0–4 (4 means 4+) | Accumulates during parole supervision; **not identified as available at release** |
| 39 | `Program_Attendances` | Number of program attendances | Scale 0–10 (10 means 10+) | Accumulates during parole supervision; **not identified as available at release** |
| 40 | `Program_UnexcusedAbsences` | Number of program unexcused absences | Scale 0–3 (3 means 3+) | Accumulates during parole supervision; **not identified as available at release** |
| 41 | `Residence_Changes` | Number of residence changes/moves (new ZIP codes) during parole | Scale 0–3 (3 means 3+) | Accumulates during parole supervision; **not identified as available at release** |
| 42 | `Avg_Days_per_DrugTest` | Average days on parole between drug tests | Scale 0.5–1,089 | Computed from drug tests during parole; **not identified as available at release** |
| 43 | `DrugTests_THC_Positive` | Percentage of drug tests positive for THC/marijuana | Scale 0–1 (1 = 100%) | Computed from tests during parole; **not identified as available at release** |
| 44 | `DrugTests_Cocaine_Positive` | Percentage of drug tests positive for cocaine | Scale 0–1 (1 = 100%) | Computed from tests during parole; **not identified as available at release** |
| 45 | `DrugTests_Meth_Positive` | Percentage of drug tests positive for methamphetamine | Scale 0–1 (1 = 100%) | Computed from tests during parole; **not identified as available at release** |
| 46 | `DrugTests_Other_Positive` | Percentage of drug tests positive for other drugs | Scale 0–1 (1 = 100%) | Computed from tests during parole; **not identified as available at release** |
| 47 | `Percent_Days_Employed` | Percentage of days employed while on parole | Scale 0–1 (1 = 100%) | Computed over parole supervision; **not identified as available at release** |
| 48 | `Jobs_Per_Year` | Jobs per year while on parole | Scale 0–8 | Computed over parole supervision; **not identified as available at release** |
| 49 | `Employment_Exempt` | Employment is not required (exempted) | Dichotomous (0=no, 1=yes) | Listed within Supervision Activities; codebook does not specify a release-time measurement; **do not treat as release-time available** |

## Audit conclusion

The codebook identifies **none of these 16 variables as measured at prison release**. All are listed under Supervision Activities for the parole supervision episode. The dataset should therefore exclude all 16 from a model intended to make a prediction at release. `Employment_Exempt` is a binary exemption indicator rather than a count or percentage, but the codebook still places it in the Supervision Activities section and does not say it is known at release. Likewise, do not infer an exact event date or assert that every recorded event occurred before or after a particular arrest: the codebook gives episode-level definitions, not individual event timestamps.

**Implementation note:** The codebook's `Violations_InstructionsNotFollowed` appears as `Violations_Instruction` in the notebook's dataset variable list. This is a naming alias to document, not a seventeenth variable.

## Suggested comment above `LEAKAGE_CANDIDATES` in `data.ipynb`

```python
# NIJ codebook positions 34–49 classify these 16 fields as
# "Supervision Activities" during the parole supervision episode:
# violations, delinquency reports, program attendance, residence
# changes, drug testing, and employment. The codebook does not identify
# any of these fields as measured/available at prison release.
# Exclude them from release-time prediction to avoid using information
# accrued during the post-release supervision episode.
# Note: codebook name Violations_InstructionsNotFollowed is represented
# in this dataset as Violations_Instruction.
# Source: NIJ Recidivism Forecasting Challenge, Appendix 2 Codebook:
# https://nij.ojp.gov/funding/recidivism-forecasting-challenge-appendix-2-codebook.pdf
```
