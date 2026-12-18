# Data provenance record

## Dataset identity

- File: `accident.csv` supplied with the project.
- Dataset: FARS accident-level records, data year 2020 (verified from the `YEAR` field).
- Shape: 35,935 records by 81 original fields.
- Unit of analysis: one crash/accident record per row. `ST_CASE` is unique for all 35,935 rows.
- Inclusion: all records in the supplied 2020 accident file.
- Target: `ALCOHOL_INVOLVED = 1` when `DRUNK_DR >= 1`, otherwise 0. `DRUNK_DR` is removed from the predictors.
- Cleaned output: 35,935 rows, 27 predictors, and the target. Administrative identifiers, coordinates, road-name text, duplicate descriptive name fields, and `DRUNK_DR` are excluded from model features. `ST_CASE` is retained only for the uniqueness check and is excluded from the feature list.
- Target counts: 26,349 records (0) and 9,586 records (1).

## Source and codebook references

The file was provided locally by the project team. Its data year and schema are consistent with the NHTSA 2020 FARS accident file. The project did not preserve the exact download transaction, original URL, retrieval date, or license metadata, so those details cannot be independently reconstructed from the local CSV alone.

- NHTSA, [Fatality Analysis Reporting System (FARS)](https://www.nhtsa.gov/research-data/fatality-analysis-reporting-system-fars), accessed 18 December 2026.
- NHTSA, [Crash API documentation](https://crashviewer.nhtsa.dot.gov/crashviewer/CrashAPI/), which documents the FARS data export by dataset, year, and state, accessed 18 December 2026.
- NHTSA, [2020 FARS/CRSS Coding and Validation Manual (DOT HS 813 251)](https://crashstats.nhtsa.dot.gov/Api/Public/ViewPublication/813251), used to interpret code labels, accessed 18 December 2026.

## Unknown and not-reported values

The notebook uses the supplied file's paired FARS `*NAME` labels to identify unknown or not-reported category values, rather than applying a blanket rule to numeric codes such as 98 or 99. It recoded 7,104 feature entries across 5,762 crash rows to the explicit `__MISSING_OR_UNKNOWN__` category. Valid codes that happen to be 98/99 in another field are not automatically changed. The audit table is regenerated as `unknown_code_audit.csv` on every run.

The exact acquisition URL/date and license remain a provenance limitation. If the project team has the original download receipt or dataset landing link, add it here before final submission.
