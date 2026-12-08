"""Render or check the manuscript tables against the verified CSVs."""

import argparse
import csv
import difflib
import re
from pathlib import Path
from statistics import mean

MODELS = {
    "M1": "ERM", "M2": "PGD-AT", "M3": "TRADES", "M4": "PGD-AT",
    "M5": "TRADES", "M6": "PGD-AT", "M7": "TRADES",
}
METHODS = {
    "uncalibrated": "Uncalibrated", "clean_ts": "Clean-TS", "adv_ts": "Adv-TS",
    "mix_ts": "Mix-TS", "margin_only": "Margin-only",
    "stability_only": "Stability-only", "ms_ts": "MS-TS",
}
DOMAINS = {
    "clean": "Clean 10k", "pgd20_native": "原生 PGD-20 10k", "autoattack_native": "AutoAttack 2k",
    "transfer_pgd20": "同范数代理迁移 PGD-20", "cross_norm_pgd20": "跨范数 PGD-20",
}
GROUPS = {"$L_\\infty$ (M2, M3)": ("M2", "M3"), "$L_2$ (M4, M5)": ("M4", "M5")}


def read(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def table(headers, rows):
    lines = [headers, ["---", *(["---:"] * (len(headers) - 1))], *rows]
    return "\n".join("| " + " | ".join(row) + " |" for row in lines)


def diagnosis(rows):
    keys = list(dict.fromkeys((row["group"], row["model"]) for row in rows))
    index = {(row["group"], row["model"], row["domain"]): row for row in rows}
    cells = []
    for group, model in keys:
        clean = index[group, model, "clean"]
        domains = ("clean", "fgm_l2" if clean["norm"] == "L2" else "fgsm", "pgd20", "autoattack")
        values = [index[group, model, domain] for domain in domains]
        formatted = [
            f"{100 * float(row['accuracy']):.2f} / {100 * float(row['confidence']):.2f} / "
            f"{100 * float(row['gap']):+.2f} / {100 * float(row['ece']):.2f}"
            for row in values
        ]
        lower = clean["scalar_lower_bound_clean_aa"]
        cells.append([f"{group} {model} {MODELS[model]}", *(cell.replace("-", "−") for cell in formatted),
                      f"{100 * float(lower):.2f}" if lower else "—"])
    return table(["运行组与模型", "Clean", "单步", "PGD-20", "AutoAttack", "下界 (pp)"], cells)


def comparison(rows, domains):
    cells = []
    indexed = {(row["model"], row["method"], row["domain"]): row for row in rows}
    if len(indexed) != len(rows):
        raise ValueError("Duplicate result rows")
    for group, models in GROUPS.items():
        for method, label in METHODS.items():
            formatted = []
            for domain in domains:
                matches = [indexed[model, method, domain] for model in models]
                ece, nll, brier, aurc = (mean(float(row[key]) for row in matches)
                                         for key in ("ece", "nll", "brier", "aurc"))
                formatted.append(f"{100 * ece:.2f} / {nll:.3f} / {brier:.3f} / {100 * aurc:.2f}")
            cells.append([group, label, *formatted])
    return table(["原生范数组", "方法", *(DOMAINS[domain] for domain in domains)], cells)


def temperatures(rows):
    index = {(row["model"], row["domain"]): row for row in rows}
    cells = []
    for model in ("M2", "M3", "M4", "M5"):
        clean, aa = (index[model, domain] for domain in ("clean_aa_prefix", "autoattack_native"))
        coeff = ", ".join(f"{float(clean[key]):+.3f}" for key in ("w0", "w_margin", "w_response"))
        temps = [f"{float(row['temperature_mean']):.3f} ± {float(row['temperature_sd']):.3f}"
                 for row in (clean, aa)]
        delta = float(aa["temperature_mean"]) - float(clean["temperature_mean"])
        cells.append([model, coeff, f"{float(clean['mix_temperature']):.3f}", *temps, f"{delta:+.4f}"])
    return table(["模型", "$w_0, w_1, w_2$", "Mix-TS 温度", "MS-TS Clean", "MS-TS AutoAttack",
                  "均值差（AA−Clean）"], cells)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tables", type=Path, required=True)
    parser.add_argument("--manuscript", type=Path, required=True)
    parser.add_argument("--write", action="store_true", help="Replace the Markdown tables")
    args = parser.parse_args()
    results = read(args.tables / "method_metrics.csv")
    generated = (
        diagnosis(read(args.tables / "stage_b_calibration.csv")),
        comparison(results, ("clean", "pgd20_native", "autoattack_native")),
        comparison(results, ("transfer_pgd20", "cross_norm_pgd20")),
        temperatures(read(args.tables / "temperature_diagnostics.csv")),
    )
    document = args.manuscript.read_text(encoding="utf-8")
    for number, rendered in enumerate(generated, start=1):
        match = re.search(rf"(?m)^(\*\*表 {number}｜[^\n]*\n\n)((?:^\|[^\n]*\n)+)", document)
        if match is None:
            raise ValueError(f"Could not locate Table {number}")
        if args.write:
            document = document[:match.start(2)] + rendered + "\n" + document[match.end(2):]
        elif match[2].rstrip() != rendered:
            diff = "\n".join(difflib.unified_diff(
                match[2].splitlines(), rendered.splitlines(), "manuscript", "verified CSV",
                n=0, lineterm="",
            ))
            raise ValueError(f"Table {number} differs from the verified CSV rendering\n{diff}")
    if args.write:
        args.manuscript.write_text(document, encoding="utf-8")
    print("Verified all four manuscript tables against their source data.")


if __name__ == "__main__":
    main()
