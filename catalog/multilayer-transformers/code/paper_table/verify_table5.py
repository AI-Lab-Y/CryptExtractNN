#!/usr/bin/env python3
"""Rebuild the seven published rows from preserved reports. Uses the standard library."""
import argparse
import csv
import hashlib
import io
from decimal import Decimal, ROUND_CEILING
from pathlib import Path
import re

HERE = Path(__file__).resolve().parent
RECORDS = HERE / "author_records"
OLD = RECORDS / "experiment_results_20261125"
SELECTION = RECORDS / "internal_notes/v49_r5_single_instance_20261127/selected_results.csv"
FAMILIES = ("Q", "K", "V", "O", "gate", "up", "down")
PAPER_DIMS = ("L", "d", "heads_per_layer", "head_width", "ffn_per_layer", "k")
SELECTED_DIMS = ("layers_L", "input_width_d", "heads_per_layer", "head_width", "ffn_units_per_layer", "local_dimension_k")


def equal(context, actual, expected):
    if actual != expected:
        raise ValueError(f"{context}: {actual!r} != {expected!r}")


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def index(rows, key):
    result = {row[key]: row for row in rows}
    equal(f"unique values of {key}", len(result), len(rows))
    return result


def four_significant_up(s):
    n = Decimal(s)
    if not n.is_finite() or n < 0:
        raise ValueError(f"expected nonnegative finite error: {s!r}")
    return n.quantize(Decimal(1).scaleb(n.adjusted() - 3), rounding=ROUND_CEILING) if n else n


def markdown_record_cells(path):
    """Keep the tables of the original runs. Later sections include timed repeats."""
    lines = path.read_text(encoding="utf-8-sig").splitlines()
    data = {}
    header = []
    for n, line in enumerate(lines, 1):
        if line.startswith("### 7.2 "):
            break
        if not line.startswith("|"):
            header = []
            continue
        cells = [c.strip() for c in line.strip().strip("|").split("|")]
        if not header:
            header = cells
            continue
        if header[0] == "编号" and re.fullmatch(r"M\d+", cells[0]):
            equal(f"{path.name}:{n} columns", len(cells), len(header))
            values = data.setdefault(cells[0], {})
            for column, value in zip(header[1:], cells[1:]):
                if column in values:
                    equal(f"{path.name}:{n} {column}", values[column][0], value)
                values[column] = (value, n)
    return data


def paper_tex_rows():
    def tex_error(cell):
        m = re.fullmatch(r"\$([\d.]+)\\!\\times\\!10\^\{(-?\d+)\}\$", cell)
        if m is None:
            raise ValueError(f"unrecognized LaTeX error: {cell}")
        return Decimal(m[1]).scaleb(int(m[2]))

    results = []
    for line in (RECORDS / "experiments.tex").read_text().splitlines():
        if not line.startswith("$("):
            continue
        model, k, sec, q, out, param = (s.strip() for s in line.strip().removesuffix(r"\\").split("&"))
        results.append((model.strip("$()").split(",") + [k], Decimal(sec), int(q.strip("$").replace("{,}", "")), tex_error(out), tex_error(param)))
    return results


def build_rows():
    for line in (OLD / "SHA256SUMS").read_text().splitlines():
        digest, filename = line.split()
        equal(f"v51 original file {filename}", hashlib.sha256((OLD / filename).read_bytes()).hexdigest(), digest)
    selected = read_csv(SELECTION)
    normalized = index(read_csv(RECORDS / "normalized_queries_20261127.csv"), "id")
    originals = index(read_csv(OLD / "per_run_results.csv"), "run_id")
    old_md = markdown_record_cells(OLD / "source_report.md")
    new_md = markdown_record_cells(RECORDS / "four_thread_report_20261126.md")
    paper = read_csv(HERE / "table5_published.csv")
    tex = paper_tex_rows()
    equal("selection/paper/LaTeX/manifest row counts", (len(selected), len(paper), len(tex), len(normalized)), (7,) * 4)
    equal("unique run IDs", set(index(selected, "run_id")), set(normalized))

    results = []
    for n, (row, published, typeset) in enumerate(zip(selected, paper, tex), 1):
        key = row["run_id"]
        source = normalized[key]
        equal(key + " selected historical run", row, originals[key])
        equal(key + " status/scope", (row["reported_status"], row["run_scope"]), ("success", "complete_run"))
        dims = [row[c] for c in SELECTED_DIMS]
        equal(key + " architecture and k", dims, [published[c] for c in PAPER_DIMS])
        equal(key + " manifest model", dims, [source[c] for c in ("layers","width","heads_per_layer","head_width","ffn_per_layer","k")])
        equal(key + " published row order", n, int(published["row"]))
        equal(key + " seed", row["seed"], source["seed"])
        equal(key + " precision", (row["precision"], row["binary128_backend_threads"]), ("binary128_mixed", "4"))

        heldout = int(row["default_output_input_count"])
        extended = int(row["extended_output_input_count"])
        equal(key + " evaluation scopes", (heldout, extended, int(row["aligned_output_input_count"])), (20, 1200, 24))
        raw = int(row["raw_F_queries_including_default_validation"])
        q = raw - heldout
        sec = Decimal(row["elapsed_case_seconds"])
        out = Decimal(row["output_default_and_extended_max_absolute"])
        param = Decimal(row["parameters_max_absolute"])
        equal(key + " query formula", [q] * 3, [int(source["raw_recovery"]), int(row["raw_F_recovery_queries_this_invocation"]), int(published["queries"])])
        equal(key + " heldout excluded", heldout, int(source["heldout_excluded"]))
        family_max = {f: Decimal(row[f + "_max_absolute"]) for f in FAMILIES}
        equal(key + " seven projections", max(family_max.values()), param)
        equal(key + " printed seconds", sec, Decimal(published["time_s"]))
        equal(key + " printed output error", four_significant_up(out), Decimal(published["max_output_abs"]))
        equal(key + " printed parameter error", four_significant_up(param), Decimal(published["max_aligned_parameter_abs"]))
        equal(key + " v51 TeX", typeset, (dims, sec, q, four_significant_up(out), four_significant_up(param)))
        # The two versions of the author's Markdown name the fields alike.
        for md in (old_md[key], new_md[key]):
            out_col = "原恢复绝对最大值" if "原恢复绝对最大值" in md else "默认与扩展绝对最大值"
            equal(key + " historical seconds", Decimal(md["运行时间 秒"][0]), sec)
            equal(key + " raw F", int(md["原始F查询数"][0].replace(",", "")), raw)
            equal(key + " output", Decimal(md[out_col][0]), out)
            equal(key + " aligned weights", Decimal(md["逐元素绝对误差最大值"][0]), param)
            for family in FAMILIES:
                equal(key + " " + family, Decimal(md[family+"绝对最大值"][0]), family_max[family])
        m = new_md[key]
        # Preserve the displayed report precision in the human-readable output.
        results.append(dict(row=n, run_id=key, seed=row["seed"],
                            **{c: published[c] for c in PAPER_DIMS},
                            time_s=published["time_s"], raw_F_incl_default20=raw, default_heldout_excluded=heldout,
                            published_recovery_F=q, output_abs_max_1220=m[out_col][0], published_output_abs=published["max_output_abs"],
                            aligned_abs_max_seven=m["逐元素绝对误差最大值"][0], published_aligned_abs=published["max_aligned_parameter_abs"],
                            worst_projection="+".join(f for f in FAMILIES if family_max[f] == param),
                            **{f+"_abs_max": m[f+"绝对最大值"][0] for f in FAMILIES},
                            md_line_time_query=m["运行时间 秒"][1], md_line_output=m[out_col][1],
                            md_line_parameter=m["逐元素绝对误差最大值"][1], md_line_seven=m["Q绝对最大值"][1],
                            source_report_path=source["source_report"], indexed_sha256=source["source_report_sha256"]))
    return results


def main():
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument("--write", action="store_true", help="regenerate the sibling table5_crosscheck.csv")
    write = args.parse_args().write
    rows = build_rows()
    out = io.StringIO(newline="")
    writer = csv.DictWriter(out, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    path = HERE / "table5_crosscheck.csv"
    if write:
        path.write_bytes(out.getvalue().encode("utf-8"))
    else:
        equal(path.name, path.read_text(encoding="utf-8"), out.getvalue())
    print("OK: 7 published rows agree with the two historical Markdown reports, v51 selection, LaTeX table and query index.")
    print("Run IDs: " + ", ".join(r["run_id"] for r in rows))


if __name__ == "__main__":
    main()
