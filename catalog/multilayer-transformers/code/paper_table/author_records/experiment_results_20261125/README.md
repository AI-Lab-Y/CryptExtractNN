# Experimental results imported from the supplied report

This directory preserves the supplied report and a reproducible transcription of
its tables. It is not an audit of the original source code, run logs, saved model
parameters, or report-linked `D:/` files. No recovery or model validation was run.

- `source_report.md`: byte-for-byte copy of the supplied Markdown report.
- `extract_report.py`: parses that report, applies the explicit notation mapping,
  checks table arithmetic, and regenerates all derived files in this directory.
- `per_run_results.csv`: M01–M15 plus separate repeated run R11; missing extended
  results for R11 are blank. Raw F recovery queries are this invocation's reported
  raw count minus the 20 default validation queries.
- `grouped_results.csv`: seven architecture groups. M10 contributes to accuracy
  maxima but is excluded from fresh-run time/query statistics. R11 is excluded
  from these distinct-target groups.
- `M10_history_as_reported.csv`: historical saved invocation counts, including
  the report's explicitly uncertain cumulative count; not a fresh-run benchmark.
- `results.json`: all results, field-level source lines, and detailed metric notes.
- `SHA256SUMS`: hashes of the source, script, and generated artifacts.

Run `python extract_report.py` to regenerate. A successful extraction checks all
16 rows' API call totals and seven-family maximum absolute errors, the union
relative maxima for M01–M15, and the 12-lag QK matrix counts. These checks only
verify internal consistency of the report transcription.

Report notation `m` means per-layer FFN width; the CSV records this as
`ffn_units_per_layer`. Manuscript totals are `total_ffn_units_m = L * width`
and `total_heads_H = L * heads_per_layer`.

All values retain only the report's displayed precision. `binary128_mixed`
is mixed arithmetic; four threads refers to the binary128 backend. Output union
maxima combine saved default and expanded results with different precision/input
protocols. The 24-input aligned checks remain separate. Fifteen saved success
records are not a first-attempt success-rate estimate or a theorem guarantee.
