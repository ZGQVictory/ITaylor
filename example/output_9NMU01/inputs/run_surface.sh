#!/bin/bash
set -euo pipefail
export LD_LIBRARY_PATH="${LD_LIBRARY_PATH:-}"
export PYTHONPATH="${PYTHONPATH:-}"
source /data2/zgq/Immuno_masif/immuno_project/setup_env.sh
export PYTHONDONTWRITEBYTECODE=1
export PYTHONUNBUFFERED=1
export PATH=/data/zgq/software/anaconda3/envs/immuno_masif/bin:"$PATH"
export CONDA_PREFIX=/data/zgq/software/anaconda3/envs/immuno_masif
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export LD_PRELOAD=/usr/lib/x86_64-linux-gnu/libtbbmalloc.so.2.5
export MASIF_TMP_DIR=/data/zgq/pmhc-TCR/SurfImmune/example/output_9NMU01/surface/tmp/
export MASIF_FP_PLY_DIR=/data/zgq/pmhc-TCR/SurfImmune/example/output_9NMU01/surface/01-surfaces/
export MASIF_FP_PDB_DIR=/data/zgq/pmhc-TCR/SurfImmune/example/output_9NMU01/surface/01-pdbs/
export MASIF_FP_PRECOMP_DIR=/data/zgq/pmhc-TCR/SurfImmune/example/output_9NMU01/surface/fp-precomputation/
export MASIF_RESID_IDX_DIR=/data/zgq/pmhc-TCR/SurfImmune/example/output_9NMU01/surface/02-resid_idx/
export MASIF_FP_DATAFILE_DIR=/data/zgq/pmhc-TCR/SurfImmune/example/output_9NMU01/surface/03-fp_datafile/
export MASIF_FP_PYMOL_PLY_DIR=/data/zgq/pmhc-TCR/SurfImmune/example/output_9NMU01/surface/03-pymol_ply/
export MASIF_CDR3_CSV=/data/zgq/pmhc-TCR/SurfImmune/example/output_9NMU01/inputs/cdr3_core8.csv
export PDB2PQR_BIN=/data/zgq/pmhc-TCR/SurfImmune/example/output_9NMU01/inputs/pdb2pqr
echo 'Running 01-test-pmhc_mesh_phch.py'
/data/zgq/software/anaconda3/envs/immuno_masif/bin/python3.8 -W ignore::FutureWarning /data/zgq/pmhc-TCR/SurfImmune/example/output_9NMU01/inputs/masif_worker.py /data2/zgq/Immuno_masif/immuno_project/source /data2/zgq/Immuno_masif/immuno_project/source/data_preparation_fpscore/01-test-pmhc_mesh_phch.py /data/zgq/pmhc-TCR/SurfImmune/example/output_9NMU01/inputs/pmhc.pdb 9NMU_pmhc ABC
echo 'Running 01-test-tcr_mesh_phch.py'
/data/zgq/software/anaconda3/envs/immuno_masif/bin/python3.8 -W ignore::FutureWarning /data/zgq/pmhc-TCR/SurfImmune/example/output_9NMU01/inputs/masif_worker.py /data2/zgq/Immuno_masif/immuno_project/source /data2/zgq/Immuno_masif/immuno_project/source/data_preparation_fpscore/01-test-tcr_mesh_phch.py /data/zgq/pmhc-TCR/SurfImmune/example/output_9NMU01/inputs/tcr.pdb 9NMU_tcr AB
echo 'Running 02-pep-resid_to_idx.py'
/data/zgq/software/anaconda3/envs/immuno_masif/bin/python3.8 -W ignore::FutureWarning /data/zgq/pmhc-TCR/SurfImmune/example/output_9NMU01/inputs/masif_worker.py /data2/zgq/Immuno_masif/immuno_project/source /data2/zgq/Immuno_masif/immuno_project/source/data_preparation_fpscore/02-pep-resid_to_idx.py 9NMU_pmhc_ABC fp_score
echo 'Running 02-tcr-resid_to_idx.py'
/data/zgq/software/anaconda3/envs/immuno_masif/bin/python3.8 -W ignore::FutureWarning /data/zgq/pmhc-TCR/SurfImmune/example/output_9NMU01/inputs/masif_worker.py /data2/zgq/Immuno_masif/immuno_project/source /data2/zgq/Immuno_masif/immuno_project/source/data_preparation_fpscore/02-tcr-resid_to_idx.py 9NMU_tcr_AB fp_score
echo 'Running 03-pep-geo_datafile.py'
/data/zgq/software/anaconda3/envs/immuno_masif/bin/python3.8 -W ignore::FutureWarning /data/zgq/pmhc-TCR/SurfImmune/example/output_9NMU01/inputs/masif_worker.py /data2/zgq/Immuno_masif/immuno_project/source /data2/zgq/Immuno_masif/immuno_project/source/data_preparation_fpscore/03-pep-geo_datafile.py 9NMU_pmhc_ABC fp_score
echo 'Running 03-tcr-geo_datafile.py'
/data/zgq/software/anaconda3/envs/immuno_masif/bin/python3.8 -W ignore::FutureWarning /data/zgq/pmhc-TCR/SurfImmune/example/output_9NMU01/inputs/masif_worker.py /data2/zgq/Immuno_masif/immuno_project/source /data2/zgq/Immuno_masif/immuno_project/source/data_preparation_fpscore/03-tcr-geo_datafile.py 9NMU_tcr_AB fp_score
