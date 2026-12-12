# ITaylor: Hierarchical Integration of Sequence and Molecular Surface Features for pHLA–TCR Recognition

![ITaylor integrates sequence and molecular surface features for pHLA–TCR recognition](Hierarchical%20Integration%20for%20pHLA-TCR%20Recognition.png)

ITaylor predicts pHLA–TCR recognition by combining paired sequence information with
surface features derived independently from monomeric pHLA and TCR structures.

For prediction from PDB structures, download and configure the MaSIF preprocessing
pipeline following the instructions in
[ITaylor-pHLA-TCR_MaSIF_pipeline](https://github.com/ZGQVictory/ITaylor-pHLA-TCR_MaSIF_pipeline).
Then update `DEFAULT_SOURCE` (the pipeline's `source/` directory) and
`DEFAULT_MASIF_PYTHON` (the Python executable in the configured `immuno_masif`
environment) in `ITaylor_predict_usingPDB.py` to match your local installation.

> **Zenodo — Data and Model Assets:** [10.5281/zenodo.22063489](https://doi.org/10.5281/zenodo.22063489)  
> **Zenodo — Complete Software and Data:** [10.5281/zenodo.22065527](https://doi.org/10.5281/zenodo.22065527)

## Installation

The provided environment targets Linux with Python 3.12 and CUDA-enabled PyTorch:

```bash
conda env create -f environment.yml
conda activate ITaylor
```

The sequence predictor loads EvolutionaryScale ESM-C 600M through
`ESMC.from_pretrained("esmc_600m")`. The model must be available in the local cache or
downloadable on first use.

## Download model and data files

Large files are not stored in Git. Download the Zenodo archives and extract them into the
repository root while preserving the following paths:

```text
sequence_weight/neg_ratio_10/fold_{0..4}/best_model.pt
surface_weight/neg_ratio_10/neg_ratio_10/fold_{0..4}/best_model.pt
data/Database_stage1/09_FINAL_deduped_reindexed_cleaned.csv
data/Database_stage1/HLA_summary.csv
data/Database_stage2/imfp/
Adaptive_correction/fold_calibration_seqonly/fold_{0..4}_val_predictions.csv
Adaptive_correction/fold_calibration_surfonly/PANDORA_pdb_output/
Adaptive_correction/fold_calibration_surfonly/tcr_only_tFold/
Adaptive_correction/fold_calibration_surfonly/output_with_pdb_files.csv
```

Use `--preflight-only` before inference to identify missing packages or files.

## Single-sample prediction

Use `ITaylor_predict_usingPDB.py` to prepare surface features from PDB structures
and predict one pHLA–TCR sample, or `ITaylor_predict.py` when MaSIF features are
already available. Both accept the HLA and TCR input forms described below.

### Predict from PDB structures

The 9NMU example uses `example/9NMU_pmhc_ABC.pdb` and
`example/9NMU_tcr_AB.pdb`, with sequences from `example/Example_detail.csv`.
Run with explicit input arguments:

```bash
python ITaylor_predict_usingPDB.py \
  --sample_id 9NMU \
  --pmhc_pdb example/9NMU_pmhc_ABC.pdb \
  --tcr_pdb example/9NMU_tcr_AB.pdb \
  --epitope TLMSAMTNL \
  --hla_allele 'HLA-A*02:01' \
  --hla_sequence GSHSMRYFFTSVSRPGRGEPRFIAVGYVDDTQFVRFDSDAASQRMEPRAPWIEQEGPEYWDGETRKVKAHSQTHRVDLGTLRGYYNQSEAGSHTVQRMYGCDVGSDWRFLRGYHQYAYDGKDYIALKEDLRSWTAADMAAQTTKHKWEAAHVAEQLRAYLEGTCVEWLRRYLENGKETLQRTDAPKTHMTHHAVSDHEATLRCWALSFYPAEITLTWQRDGEDQTQDTELVETRPAGDGTFQKWAAVVVPSGQEQRYTCHVQHEGLPKPLTLRWEP \
  --tcra KEVEQNSGPLSVPEGAIASLNCTYSDRGSQSFFWYRQYSGKSPELIMFIYSNGDKEDGRFTAQLNKASQYVSLLIRDSQPSDSATYLCAVNNARLMFGDGTQLVVKP \
  --tcrb GVTQTPKHLITATGQRVTLRCSPRSGDLSVYWYQQSLDQGLQFLIQYYNGEERAKGNILERFSAQQFPDLHSELNLSSLELGDSALYFCASSVAGSPEAFFGQGTRLTVV \
  --cdr3a CAVNNARLMF \
  --cdr3b CASSVAGSPEAFF \
  --seq_device cpu \
  --surf_device cpu \
  --output_dir example/output_9NMU01
```

Outputs are saved to `example/output_9NMU01/`. For a folder that already contains
generated surfaces, append `--reuse-surface` to the same command to rerun prediction.
The example prints:

```text
fusion_prob=0.81787479
```

Surface preparation runs in the separate `immuno_masif` environment. Set
`--masif_source /path/to/immuno_project/source` and
`--masif_python /path/to/envs/immuno_masif/bin/python` for your installation.
Chains are inferred from the sequences; use `--pmhc_chains ABC --tcr_chains AB`
to specify them explicitly. `--prepare-only` generates surface features without
running prediction.

### Predict from existing MaSIF features

The complete sequences for the 9NMU example are:

```bash
HLA_SEQUENCE='GSHSMRYFFTSVSRPGRGEPRFIAVGYVDDTQFVRFDSDAASQRMEPRAPWIEQEGPEYWDGETRKVKAHSQTHRVDLGTLRGYYNQSEAGSHTVQRMYGCDVGSDWRFLRGYHQYAYDGKDYIALKEDLRSWTAADMAAQTTKHKWEAAHVAEQLRAYLEGTCVEWLRRYLENGKETLQRTDAPKTHMTHHAVSDHEATLRCWALSFYPAEITLTWQRDGEDQTQDTELVETRPAGDGTFQKWAAVVVPSGQEQRYTCHVQHEGLPKPLTLRWEP'
TCRA='KEVEQNSGPLSVPEGAIASLNCTYSDRGSQSFFWYRQYSGKSPELIMFIYSNGDKEDGRFTAQLNKASQYVSLLIRDSQPSDSATYLCAVNNARLMFGDGTQLVVKP'
TCRB='GVTQTPKHLITATGQRVTLRCSPRSGDLSVYWYQQSLDQGLQFLIQYYNGEERAKGNILERFSAQQFPDLHSELNLSSLELGDSALYFCASSVAGSPEAFFGQGTRLTVV'


python ITaylor_predict.py \
  --epitope TLMSAMTNL --hla_allele 'HLA-A*02:01' \
  --hla_sequence "$HLA_SEQUENCE" --tcra "$TCRA" --tcrb "$TCRB" \
  --cdr3a CAVNNARLMF --cdr3b CASSVAGSPEAFF \
  --pmhc_masif_dir example/9NMU_pHLA01 \
  --tcr_masif_dir example/9NMU_TCR01 \
  --seq_device cpu --surf_device cpu \
  --output_dir example/output_9NMU_features
```

The example prints:

```text
fusion_prob=0.81787479
```

Use `--seq_device cuda:0 --surf_device cuda:1` to run inference on GPUs.
`--output_dir` saves `prediction.json`, `resolved_inputs.json`, `meta_features.csv`
and a prediction log. The PDB entry point also saves the generated MaSIF features.

### HLA and TCR input options

| Component          | Accepted input                                                                                                         |
| ------------------ | ---------------------------------------------------------------------------------------------------------------------- |
| Peptide            | `--epitope SEQUENCE`                                                                                                   |
| HLA allele         | `--hla_allele 'HLA-A*02:01'`; the sequence is retrieved from `data/Database_stage1/HLA_summary.csv`                    |
| HLA sequence       | `--hla_sequence SEQUENCE`; also supply `--hla_allele` unless the sequence uniquely identifies an allele in the summary |
| TCR alpha sequence | `--tcra SEQUENCE`, optionally with `--cdr3a CDR3`                                                                      |
| TCR beta sequence  | `--tcrb SEQUENCE`, optionally with `--cdr3b CDR3`                                                                      |
| TCR alpha genes    | `--cdr3a CDR3 --trav TRAV --traj TRAJ`                                                                                 |
| TCR beta genes     | `--cdr3b CDR3 --trbv TRBV --trbj TRBJ`                                                                                 |

If an HLA allele is not found, provide `--hla_sequence`. When both allele and
sequence are supplied, the supplied sequence is used. Each TCR chain independently
accepts a sequence or CDR3/V/J inputs. CDR3 sequences include the conserved initial
C and terminal F/W; omitted CDR3s are inferred from TCR sequences with ANARCI.

V/J/CDR3 reconstruction uses stitchr with **human** references. Install stitchr
and its HUMAN reference in the prediction environment; `--stitchr_data_dir` can
specify a reference directory containing `HUMAN/TRA.fasta` and `HUMAN/TRB.fasta`.
ANARCI and HMMER are required for automatic CDR3 annotation and variable-domain
trimming. Uppercase gene flags (`--TRAV`, `--TRAJ`, `--TRBV`, `--TRBJ`) are also accepted.

The PDB entry point accepts these options as command-line flags or JSON fields.
Command-line values override JSON values.

### Required surface files

`--pmhc_masif_dir` must directly contain pHLA `p1_*` files and `--tcr_masif_dir`
the TCR `p2_*` files:

```text
{p1|p2}_rho_wrt_center.npy
{p1|p2}_theta_wrt_center.npy
{p1|p2}_mask.npy
{p1|p2}_input_feat_charge.npy
{p1|p2}_input_feat_ddc.npy
{p1|p2}_input_feat_hbond.npy
{p1|p2}_input_feat_hphob.npy
{p1|p2}_input_feat_si.npy
```

Append `--preflight-only` to check inputs and dependencies without loading models.
Model paths can be set with `--seq_model_dir` and `--surf_model_dir`.
Run either script with `--help` for all options.

### Optional structure-quality scores

Both single-sample scripts accept the following optional structure-quality scores (defaults: `phla_dope_per_res` uses the training-set mean minus one standard deviation; all TCR confidence scores default to 1.0 for RCSB structures or free-state structures from Molecular Dynamics). Supply the corresponding raw values for the generated pHLA / TCR monomers.

_The single-sample scripts do not automatically extract these scores from the input
PDBs. Read them from the original PANDORA/tFold outputs and pass them explicitly
when available._

| Option                | Value to supply                                                       |
| --------------------- | --------------------------------------------------------------------- |
| `--phla_dope_per_res` | PANDORA total DOPE score divided by the number of residues in its PDB |
| `--tcr_lddt`          | tFold `Predicted lDDT-Ca score`, on the 0–1 scale                     |
| `--tcr_ptm`           | tFold `Predicted pTM score`, on the 0–1 scale                         |
| `--tcr_iptm`          | tFold `Predicted ipTM score`, on the 0–1 scale                        |


For a specific case, the PDB command with optional scores is:

```bash
python ITaylor_predict_usingPDB.py \
  --sample_id 9NMU \
  --pmhc_pdb example/9NMU_pmhc_ABC.pdb \
  --tcr_pdb example/9NMU_tcr_AB.pdb \
  --epitope TLMSAMTNL --hla_allele 'HLA-A*02:01' \
  --hla_sequence "$HLA_SEQUENCE" --tcra "$TCRA" --tcrb "$TCRB" \
  --cdr3a CAVNNARLMF --cdr3b CASSVAGSPEAFF \
  --phla_dope_per_res -2.5 \
  --tcr_lddt 0.9328 --tcr_ptm 0.8798 --tcr_iptm 0.8434 \
  --seq_device cpu --surf_device cpu \
  --output_dir example/output_9NMU_quality
```

For existing MaSIF features, pass the same options to `ITaylor_predict.py`:

```bash
python ITaylor_predict.py \
  --epitope TLMSAMTNL --hla_allele 'HLA-A*02:01' \
  --hla_sequence "$HLA_SEQUENCE" --tcra "$TCRA" --tcrb "$TCRB" \
  --cdr3a CAVNNARLMF --cdr3b CASSVAGSPEAFF \
  --pmhc_masif_dir example/9NMU_pHLA01 \
  --tcr_masif_dir example/9NMU_TCR01 \
  --phla_dope_per_res -2.5 \
  --tcr_lddt 0.9328 --tcr_ptm 0.8798 --tcr_iptm 0.8434 \
  --seq_device cpu --surf_device cpu \
  --output_dir example/output_9NMU_features_quality
```

The four quality values in these commands are illustrative; replace them with the
scores for your specific pHLA-TCR pairs. 

## Batch testing

Use `ITaylor_test.py` for CSV files matching `TEST_*.csv`:

```bash
python ITaylor_test.py --preflight-only

python ITaylor_test.py \
  --seq_model_dir sequence_weight/neg_ratio_10 \
  --surf_model_dir surface_weight/neg_ratio_10 \
  --test_dir data/Database_stage1/test_outputs \
  --database_csv data/Database_stage1/09_FINAL_deduped_reindexed_cleaned.csv \
  --mhc_pseudo data/Database_stage1/MHC_psuedo.dat \
  --imfp_dir data/Database_stage2/imfp \
  --output_dir predictions/ITaylor_test \
  --seq_device cuda:0 \
  --surf_device cuda:1 \
  --batch_size 64
```

Each input CSV must contain:

```text
id,hla_allele,Epitope,hla_alpha123_mature,tcra_variable,tcrb_variable,id_tcr
```

Unlike the single-sample entry points, `ITaylor_test.py` automatically reads
structure-quality scores from the PANDORA/tFold PDB headers. It does not accept the
four single-sample quality flags. Prepare the following files under
`analysis_code_newneg_seq/fold_calibration_surfonly/`:

```text
output_with_pdb_files.csv          # maps sample id to pdb_file
PANDORA_pdb_output/<pdb_file>      # contains DOPE score:
tcr_only_tFold/tcr_<id_tcr:06d>.pdb
```

The tFold PDBs must contain `Predicted lDDT-Ca score:`, `Predicted pTM score:` and
`Predicted ipTM score:` records. The script divides PANDORA DOPE by the PDB residue
count, matches scores using `id` / `id_tcr`, and applies the saved training-set
normalization. `--imfp_dir` selects surface feature files; it does not change these
structure-quality source paths.

The optional `label` column enables AUROC and AUPRC calculation. By default,
`ITaylor_test.py` writes all outputs to `predictions/ITaylor_test/`. Use
`--output_dir` to select a different directory. The output files are:

```text
ITaylor_test.log
<input>_meta_N5_predictions.csv
<input>_metrics.json
summary_metrics_N5.json
```

The prediction CSV contains the final `ITaylor_score` column. Metric JSON files are
only created when labels are present.

## Training

### Stage 1: sequence model

Script: `Train_stage1_logging.py`

First generate the positive-sequence ESM-C embeddings from
`data/Database_stage1/outputs_split/training_positive.csv`:

```bash
python ESM-process.py
```

`ESM-process.py` uses fixed input/output paths and writes the filtered embeddings and
metadata to `data/Database_stage1/esm-embedding/`.

Required files:

```text
data/Database_stage1/esm-embedding/training_positive_clear_peplen7_esm_embeddings_float32.pt
data/Database_stage1/esm-embedding/training_positive_metadata_clear_peplen7.pt
data/Database_stage1/outputs_split/training_negative_clear_peplen7_merged.csv
```

Train all five folds:

```bash
python Train_stage1_logging.py \
  --data_dir data/Database_stage1/esm-embedding \
  --neg_ratio 10 \
  --output_dir sequence_weight \
  --training_details_dir sequence_weight/running_details \
  --device cuda:0 \
  --max_epochs 50
```

Add `--fold 0`, ..., `--fold 4` to train only one fold. Models are saved under:

```text
sequence_weight/neg_ratio_10/fold_<N>/
```

### Stage 2: surface model

Script: `Train_stage2_surfonly_logging.py`

Required files:

```text
data/Database_stage1/outputs_split/training_positive_clear_peplen7.csv
data/Database_stage1/outputs_split/training_negative_clear_peplen7_v1.csv
data/Database_stage2/imfp/train_pmhc/pmhc_<ID>/p1_*.npy
data/Database_stage2/imfp/train_tcr/tcr_<ID>/p2_*.npy
```

Train one fold:

```bash
python Train_stage2_surfonly_logging.py \
  --imfp_dir data/Database_stage2/imfp \
  --pos_csv_path data/Database_stage1/outputs_split/training_positive_clear_peplen7.csv \
  --neg_csv_path data/Database_stage1/outputs_split/training_negative_clear_peplen7_v1.csv \
  --fold 0 \
  --gpu 0 \
  --neg_ratio 10 \
  --max_epochs 30 \
  --output_dir surface_weight/neg_ratio_10
```

Repeat the command for folds 1–4. Models are saved under:

```text
surface_weight/neg_ratio_10/neg_ratio_10/fold_<N>/
```

Use the configuration JSON stored with each released model for exact reproduction.

### Adaptive correction

XGBoost and AlphaNet training is documented in
[`Adaptive_correction/README.md`](Adaptive_correction/README.md).

## Predictor APIs

The lower-level predictors can be imported directly when only one model branch is
needed.

```python
from predict_stage1_logging import Stage1Predictor

predictor = Stage1Predictor(
    model_dir="sequence_weight/neg_ratio_10",
    device="cuda:0",
)
probability = predictor.predict_single(epitope, hla_sequence, tcra, tcrb)
```

```python
from predict_stage2_surfonly_logging import Stage2SurfOnlyPredictor

predictor = Stage2SurfOnlyPredictor(
    model_dir="surface_weight/neg_ratio_10",
    imfp_dir="data/Database_stage2/imfp",
    device="cuda:0",
)
probability = predictor.predict_single(pmhc_id, tcr_id)
```

These branch probabilities are not the final `ITaylor_score`; use
`ITaylor_predict.py` or `ITaylor_test.py` for the complete pipeline.

## License

This project is licensed under the Apache License 2.0.
See the [LICENSE](LICENSE) file for details.
