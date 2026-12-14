# covalent-processing-boltz2

Reproducible data-preparation and analysis workflows accompanying the research
paper.

## Setup

Install the project and its locked dependencies:

```bash
uv sync
```

The source datasets are included at `data/raw/complex_records.csv` and
`data/raw/CovInDB.csv`.

## Dataset attribution

The dataset provided in this folder is extracted from CovalentInDB 2.0
(http://cadd.zju.edu.cn/cidb/). It is used here solely for demonstration
purposes. All rights to the original data belong to the CovalentInDB authors.
Please cite their original papers if you use this data.

1. Du, H., Zhang, X., Wu, Z., Zhang, O., Gu, S., Wang, M., Zhu, F., Li, D.,
   Hou, T., & Pan, P. (2024). CovalentInDB 2.0: an updated comprehensive
   database for structure-based and ligand-based covalent inhibitor design and
   screening. Nucleic acids research, gkae946. Advance online publication.
   https://doi.org/10.1093/nar/gkae946
2. Du, H., Gao, J., Weng, G., Ding, J., Chai, X., Pang, J., Kang, Y., Li, D.,
   Cao, D., & Hou, T. (2021). CovalentInDB: a comprehensive database
   facilitating the discovery of covalent inhibitors. Nucleic acids research,
   49(D1), D1122–D1129. https://doi.org/10.1093/nar/gkaa876

## Monocovalent workflow

With the source dataset in its standard location, run the full workflow with:

```bash
uv run monocovalent-pipeline
```

This creates `curated.csv`, `smarts_matches.csv`, and `reaction_products.csv`
under `data/intermediate/monocovalent`, then writes the final YAML files to
`data/final/monocovalent`. The input, SMARTS, intermediate, and output paths can
all be overridden with command-line options. Add `--batches N` to use the same
batched YAML export supported by the individual export command.

### Prepare the monocovalent dataset

```bash
uv run monocovalent-prepare-data \
  --input-csv data/raw/complex_records.csv \
  --output-csv data/intermediate/monocovalent/curated.csv
```

The command validates the input schema, applies the monocovalent filters,
canonicalizes the retained SMILES values with RDKit, and reports the number of
retained records. Filtering before canonicalization prevents invalid structures
outside the monocovalent dataset from blocking its preparation.

### Step 1: match monocovalent ligands to reaction SMARTS

```bash
uv run monocovalent-step1-match-smarts \
  --input-csv data/intermediate/monocovalent/curated.csv \
  --smarts-csv data/raw/monocovalent_smarts.csv \
  --output-csv data/intermediate/monocovalent/smarts_matches.csv
```

This emits one row per compatible ligand/SMARTS match. A rule matches only when
its reactant-side SMARTS occurs in the ligand and its `WH_type` equals the
ligand's `Warhead` value.

### Step 2: identify the monocovalent reacting atom

```bash
uv run monocovalent-step2-get-atom-id \
  --input-csv data/intermediate/monocovalent/smarts_matches.csv \
  --output-csv data/intermediate/monocovalent/reaction_products.csv
```

For each matched ligand, this applies its reaction SMARTS, preserves atom map
`:1` on the reacting product atom, and assigns that atom a reproducible ID based
on its element and RDKit canonical rank.

### Step 3: export monocovalent Boltz2 YAML files

By default, all YAML files are written to `data/final/monocovalent`:

```bash
uv run monocovalent-step3-write-yaml \
  --input-csv data/intermediate/monocovalent/reaction_products.csv
```

To distribute the files across a fixed number of nearly equal batches, use
`--batches`. For example, this creates `monocovalent_batch1` through
`monocovalent_batch4` under `data/final`:

```bash
uv run monocovalent-step3-write-yaml \
  --input-csv data/intermediate/monocovalent/reaction_products.csv \
  --batches 4
```

The protein sequence, MSA path, chain IDs, residue, and affinity specification
are intentionally fixed for this demonstration.

Run the tests with `uv run pytest`.

## Biscovalent workflow

Run the complete biscovalent workflow from the standard raw inputs with:

```bash
uv run biscovalent-pipeline
```

This retains `curated.csv`, `smarts_matches.csv`, and `reaction_products.csv`
under `data/intermediate/biscovalent`, then writes the final YAML file to the
fixed `data/final/biscovalent` directory. Use `--input-csv`, `--smarts-csv`, or
`--intermediate-dir` to override the corresponding input and working paths.

To run only the curation step:

```bash
uv run biscovalent-prepare-data \
  --input-csv data/raw/complex_records.csv \
  --output-csv data/intermediate/biscovalent/curated.csv
```

This selects the `4YA9` record and canonicalizes its SMILES value with RDKit.

### Step 1: match biscovalent ligands to reaction SMARTS

```bash
uv run biscovalent-step1-match-smarts \
  --input-csv data/intermediate/biscovalent/curated.csv \
  --smarts-csv data/raw/biscovalent_smarts.csv \
  --output-csv data/intermediate/biscovalent/smarts_matches.csv
```

This canonicalizes each ligand SMILES and emits one row for every matching
reactant-side SMARTS. The biscovalent workflow matches by molecular substructure
and retains the original `Warhead` alongside the matched rule's `WH_type`.

### Step 2: apply the biscovalent reaction

```bash
uv run biscovalent-step2-get-atom-id \
  --input-csv data/intermediate/biscovalent/smarts_matches.csv \
  --output-csv data/intermediate/biscovalent/reaction_products.csv
```

This applies each matched reaction, appends the product SMILES, assigns atom IDs
to mapped atoms `:1` and `:2`, and records row-level failures in `error` without
discarding the affected input row.

### Step 3: export the biscovalent YAML file

```bash
uv run biscovalent-step3-write-yaml \
  --input-csv data/intermediate/biscovalent/reaction_products.csv
```

This writes the final biscovalent Boltz2 input to `data/final/biscovalent`. The
protein sequence, protein atom specifications, chain IDs, and affinity property
are fixed for this demonstration. Rows containing upstream reaction errors are
rejected rather than exported.

## Analyze cofolding results

The standalone reference scripts used after running the generated YAML files
through the external cofolding tool are kept in `scripts/analysis`:

- `step4_rmsd_calculation.py` computes structural RMSD results.
- `step5_statistical_analysis.py` performs the subsequent statistical analysis.
- `step6_affinity_correlation.py` compares predicted and experimental affinity.

These scripts are provided unchanged to support reproduction of the paper's
reported results. They are not invoked by the YAML-preparation pipelines.

Prepare the experimental-affinity subset required by the correlation script
with:

```bash
uv run affinity-curate
```

This selects records whose `Target` is exactly `P0DTD1` and whose `Site` is
exactly `CYS-145`. It validates the expected 553-record result and writes
`data/analysis/CovInDB_P0DTD1_Cys145_553entries.csv`. Use `--input-csv` and
`--output-csv` to override the standard paths.

## Citation

If you use this project in your research, please cite it appropriately.

## Support

For issues, questions, or contributions, please open an issue in the repository.

## Disclaimer

This source code project is provided as an example for educational and illustrative purposes only. While efforts have been made to ensure the accuracy and reliability of the code, no guarantee is made regarding its suitability for any specific purpose.

By accessing and using this source code, you agree that:

1. The code is provided "as is" without warranty of any kind, express or implied.
2. You acknowledge that you are solely responsible for any consequences resulting from the use of this code.
3. The author(s) and contributors of this code shall not be liable for any direct, indirect, incidental, special, exemplary, or consequential damages (including, but not limited to, procurement of substitute goods or services; loss of use, data, or profits; or business interruption) arising in any way out of the use of this code, even if advised of the possibility of such damage.
4. Copyright © 2025 Iktos. All rights reserved.

  
This disclaimer does not limit or exclude any liability for death or personal injury resulting from negligence, fraud, or any other liability that cannot be excluded or limited under applicable law.

Use of this source code project implies acceptance of these terms.
