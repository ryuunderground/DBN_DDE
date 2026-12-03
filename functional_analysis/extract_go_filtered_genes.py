"""
From the ClueGO results of the short/inter/long clusters (functional_analysis/cluego_result/*.xls,
p-value cutoff applied), select the 23 interferon/antiviral-related GO terms shared
by all clusters, and extract genes that are linked to those terms and
expressed in all three samples.

Overwrites DBN-DDE_inputs/{short,inter,long}_input.csv (25 genes).
extract_common_genes.py (plain intersection, 36 genes) is an older version and no longer used.

Output format: columns = POD, rows = genes
"""

import pandas as pd
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]   # repository root
OUTPUT_DIR = ROOT / "DBN-DDE_inputs"

CLUEGO_SOURCES = {
    "short": ROOT / "functional_analysis/cluego_result/cluego_table_short_c2.xls",
    "inter": ROOT / "functional_analysis/cluego_result/cluego_table_inter_c1.xls",
    "long":  ROOT / "functional_analysis/cluego_result/cluego_table_long_c2.xls",
}

EXPR_SOURCES = {
    "short": ROOT / "functional_analysis/short/cluster_lists/short_cluster2_expr.csv",
    "inter": ROOT / "functional_analysis/inter/cluster_lists/inter_cluster1_expr.csv",
    "long":  ROOT / "functional_analysis/long/cluster_lists/long_cluster2_expr.csv",
}

# Of the GO terms shared by short_c2 / inter_c1 / long_c2 (26 after p-value cutoff),
# the 23 interferon/antiviral-related terms
# (natural killer cell mediated immunity, regulation of nuclease activity,
#  interleukin-27-mediated signaling pathway are excluded)
SELECTED_GO_IDS = {
    "GO:0001819", "GO:0002831", "GO:0009615", "GO:0019079", "GO:0032481",
    "GO:0032608", "GO:0032648", "GO:0032728", "GO:0034340", "GO:0035455",
    "GO:0039528", "GO:0045069", "GO:0045071", "GO:0045088", "GO:0045824",
    "GO:0048525", "GO:0050792", "GO:0051607", "GO:0060700", "GO:0098586",
    "GO:0140546", "GO:1900246", "GO:1903900",
}


def genes_from_cell(cell: str) -> set[str]:
    # ClueGO cell format: "[GENE1, GENE2, GENE3]"
    return {g.strip() for g in cell.strip("[]").split(",") if g.strip()}


def main():
    OUTPUT_DIR.mkdir(exist_ok=True)

    # 1) Per sample: union of genes linked to the 23 selected terms
    term_genes_by_sample = {}
    for name, path in CLUEGO_SOURCES.items():
        df = pd.read_excel(path)
        df["ID"] = df["ID"].astype(str).str.strip()
        selected = df[df["ID"].isin(SELECTED_GO_IDS)]
        genes = set()
        for cell in selected["Associated Genes Found"]:
            genes |= genes_from_cell(cell)
        term_genes_by_sample[name] = genes
        print(f"{name}: term-associated genes = {len(genes)}")

    # 2) Load expression data (gene x POD) and keep only term-linked genes
    expr_dfs = {
        name: pd.read_csv(path, index_col="GeneName")
        for name, path in EXPR_SOURCES.items()
    }
    filtered_by_sample = {}
    for name in EXPR_SOURCES:
        present = set(expr_dfs[name].index) & term_genes_by_sample[name]
        filtered_by_sample[name] = present
        print(f"{name}: term genes also in expr data = {len(present)}")

    # 3) Final selection: genes expressed in all three samples
    common_genes = sorted(
        filtered_by_sample["short"] & filtered_by_sample["inter"] & filtered_by_sample["long"]
    )
    print(f"\nFinal number of common genes (interferon/antiviral term filter): {len(common_genes)}")
    print(common_genes)

    # 4) Save (DBN-DDE_inputs/{short,inter,long}_input.csv -- the current default pipeline,
    #    replacing the plain-intersection output of extract_common_genes.py)
    for name, expr_df in expr_dfs.items():
        filtered = expr_df.loc[common_genes]
        out_path = OUTPUT_DIR / f"{name}_input.csv"
        filtered.to_csv(out_path)
        print(f"{name}: {filtered.shape[0]} genes x {filtered.shape[1]} POD -> {out_path}")


if __name__ == "__main__":
    main()
