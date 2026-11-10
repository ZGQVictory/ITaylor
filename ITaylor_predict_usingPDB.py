#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Run in pmhc-III; prepare PDB surfaces in immuno_masif, then reuse ITaylor.

See docs/ITaylor_usingPDB/README.md for sequence and V/J/CDR3 examples.
All relative paths (including JSON input paths) are relative to this script.
"""
from __future__ import annotations

import argparse
import ast
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shlex
import shutil
import signal
import subprocess
import sys
import time

import ITaylor_predict as original
from ITaylor_inputs import (
    annotate_tcr, canonical_hla, clean_sequence, resolve_hla, resolve_sequences, stitch_chain,
)

ROOT = original.ROOT
DEFAULT_SOURCE = Path('~/data2/Immuno_masif/immuno_project/source')
DEFAULT_MASIF_PYTHON = Path('~/data/software/anaconda3/envs/immuno_masif/bin/python')
SEQUENCE_FIELDS = ('epitope', 'hla_sequence', 'tcra', 'tcrb', 'cdr3a', 'cdr3b')

# Child bootstrap only adds progress timings to the shared PyMesh operations.
# No shared source files are rewritten.
MASIF_WORKER = '''import functools, runpy, sys, time
sys.path.insert(0, sys.argv.pop(1))
import pymesh
def timed(name, function):
    @functools.wraps(function)
    def call(*args, **kwargs):
        print('[mesh] start ' + name, flush=True)
        start = time.monotonic()
        result = function(*args, **kwargs)
        print('[mesh] done %s (%.2fs)' % (name, time.monotonic()-start), flush=True)
        return result
    return call
for name in ('remove_duplicated_vertices', 'remove_degenerated_triangles',
             'split_long_edges', 'collapse_short_edges', 'remove_obtuse_triangles',
             'resolve_self_intersection', 'remove_duplicated_faces',
             'compute_outer_hull', 'remove_isolated_vertices'):
    setattr(pymesh, name, timed(name, getattr(pymesh, name)))
sys.argv = sys.argv[1:]
runpy.run_path(sys.argv[0], run_name='__main__')
'''


def build_parser():
    parser = original.build_parser()
    parser.description = __doc__.split('\n')[0]
    for action in parser._actions:
        if action.dest in (*SEQUENCE_FIELDS, 'hla_allele', 'pmhc_masif_dir', 'tcr_masif_dir'):
            action.required = False
        if action.dest in ('pmhc_masif_dir', 'tcr_masif_dir'):
            action.help = argparse.SUPPRESS
    # Preserve packaged weight defaults when present; otherwise use this checkout's
    # ensembles identified by the calibration companion scripts.
    for name, fallback in (
        ('seq_model_dir', 'runs-128_oldneg_newneg/stage1_ratio10_B128_focal_newneg/neg_ratio_10'),
        ('surf_model_dir', 'runs/stage2_surfnew/neg_ratio10/neg_ratio_10'),
    ):
        if not original.resolve_path(parser.get_default(name)).is_dir():
            parser.set_defaults(**{name: fallback})
    parser.add_argument('--input_json', help='JSON object of input options; CLI options override it')
    parser.add_argument('--pmhc_pdb', help='pHLA PDB, or complex PDB containing both partners')
    parser.add_argument('--tcr_pdb', help='TCR PDB; defaults to --pmhc_pdb')
    parser.add_argument('--pmhc_chains', help='HLA,beta2m,peptide chain IDs, e.g. ABC; inferred if omitted')
    parser.add_argument('--tcr_chains', help='Alpha,beta chain IDs, e.g. DE; inferred if omitted')
    parser.add_argument('--sample_id', default='sample', help='Letters, numbers, dash and dot only')
    parser.add_argument('--masif_source', default=str(DEFAULT_SOURCE))
    parser.add_argument('--masif_python', default=str(DEFAULT_MASIF_PYTHON))
    parser.add_argument('--masif_tbb_malloc', default='/lib/x86_64-linux-gnu/libtbbmalloc.so.2',
                        help='Preload allocator in MaSIF child processes to avoid old/new TBB conflict; empty disables')
    parser.add_argument('--masif_timeout', type=float, default=3600,
                        help='Maximum seconds for surface preparation (default: 3600)')
    parser.add_argument('--cdr3a_core', help='Override centered 8-residue alpha surface core')
    parser.add_argument('--cdr3b_core', help='Override centered 8-residue beta surface core')
    parser.set_defaults(output_dir='predictions/ITaylor_usingPDB')
    parser.add_argument('--reuse-surface', action='store_true', help='Reuse only matching, validated surfaces')
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument('--prepare-only', action='store_true', help='Generate and validate MaSIF files; skip prediction')
    modes.add_argument('--resolve-only', action='store_true', help='Resolve sequences and PDB chains only')
    return parser


def parse_args(argv=None):
    parser = build_parser()
    probe = argparse.ArgumentParser(add_help=False)
    probe.add_argument('--input_json')
    known, _ = probe.parse_known_args(argv)
    if known.input_json:
        with original.resolve_path(known.input_json).open(encoding='utf-8') as handle:
            data = json.load(handle)
        allowed = {a.dest for a in parser._actions} - {'help', 'input_json'}
        if not isinstance(data, dict) or set(data) - allowed:
            raise ValueError('Input JSON must be an object containing supported argument names')
        parser.set_defaults(**data)
    return parser.parse_args(argv)


def read_structure(path):
    from Bio.PDB import PDBParser
    from Bio.SeqUtils import seq1
    structure = PDBParser(QUIET=True).get_structure(path.stem, str(path))
    model = next(structure.get_models())
    residues = {ch.id: [r for r in ch if r.id[0] == ' ' and r.resname in
                {'ALA','CYS','ASP','GLU','PHE','GLY','HIS','ILE','LYS','LEU','MET','ASN','PRO','GLN','ARG','SER','THR','VAL','TRP','TYR'}]
                for ch in model}
    sequences = {ch: ''.join(seq1(r.resname) for r in rs) for ch, rs in residues.items() if rs}
    return model, residues, sequences


def matching_chain(sequences, query, excluded=(), optional=False):
    from Bio.Align import PairwiseAligner
    aligner = PairwiseAligner(mode='local', match_score=2, mismatch_score=-2,
                              open_gap_score=-5, extend_gap_score=-0.5)
    candidates = []
    for chain, sequence in sequences.items():
        if chain in excluded or not sequence:
            continue
        best = aligner.align(query, sequence)[0]
        matched = sum(sum(a == b for a, b in zip(query[a0:a1], sequence[b0:b1]))
                      for (a0, a1), (b0, b1) in zip(*best.aligned))
        aligned = sum(a1 - a0 for a0, a1 in best.aligned[0])
        if aligned and matched / aligned >= 0.95 and matched / len(query) >= 0.80:
            candidates.append(chain)
    if not candidates and optional:
        return None
    if len(candidates) != 1:
        raise ValueError(f'Cannot infer a unique chain ({candidates}); supply --pmhc_chains/--tcr_chains')
    return candidates[0]


def resolve_chains(args):
    pm_model, pm_residues, pm_seqs = read_structure(args.pmhc_pdb)
    tc_model, tc_residues, tc_seqs = read_structure(args.tcr_pdb)
    if args.pmhc_chains:
        pm = args.pmhc_chains.replace(',', '').replace(' ', '')
        if len(pm) not in (2, 3):
            raise ValueError('--pmhc_chains expects HLA,beta2m,peptide (3 IDs), or HLA,peptide (2 IDs)')
        hla, peptide = pm[0], pm[-1]
        b2m = pm[1] if len(pm) == 3 else None
        if peptide not in pm_seqs or pm_seqs[peptide] != args.epitope:
            raise ValueError('Selected peptide chain does not exactly match --epitope')
        matching_chain({hla: pm_seqs.get(hla, '')}, args.hla_sequence)
    else:
        peptide = matching_chain({c:s for c,s in pm_seqs.items() if s == args.epitope}, args.epitope)
        hla = matching_chain(pm_seqs, args.hla_sequence, [peptide])
        # Recognize beta2m by sequence, not length (a complex PDB also contains TCRs).
        b2m_seq = 'IQRTPKIQVYSRHPAENGKSNFLNCYVSGFHPSDIEVDLLKNGERIEKVEHSDLSFSKDWSFYLLYYTEFTPTEKDEYACRVNHVTLSQPKIVKWDRDM'
        remaining = {c:s for c,s in pm_seqs.items() if c not in (hla, peptide)}
        b2m = matching_chain(remaining, b2m_seq, optional=True)
    if args.tcr_chains:
        tc = args.tcr_chains.replace(',', '').replace(' ', '')
        if len(tc) != 2:
            raise ValueError('--tcr_chains expects alpha,beta (2 IDs)')
        alpha, beta = tc
        matching_chain({alpha: tc_seqs.get(alpha, '')}, args.tcra)
        matching_chain({beta: tc_seqs.get(beta, '')}, args.tcrb)
    else:
        alpha = matching_chain(tc_seqs, args.tcra)
        beta = matching_chain(tc_seqs, args.tcrb, [alpha])
    pm_map = {hla:'A', peptide:'C'}
    if b2m:
        pm_map[b2m] = 'B'
    if len(pm_map) != (3 if b2m else 2) or alpha == beta:
        raise ValueError('A chain cannot serve multiple molecular roles')
    for chain, core in ((alpha, args.cdr3a_core), (beta, args.cdr3b_core)):
        if tc_seqs.get(chain, '').count(core) != 1:
            raise ValueError(f'CDR3 core {core} is missing/ambiguous in PDB chain {chain}; supply a matching structure')
    return ((pm_model, pm_residues, pm_map), (tc_model, tc_residues, {alpha:'D', beta:'E'}))


def surface_chain_ids(chains):
    """Pass actual input IDs to MaSIF; keep all other chains until after protonation."""
    pm_model, _, pm_map = chains[0]
    tc_map = chains[1][2]
    pm_roles = {role: chain for chain, role in pm_map.items()}
    tc_roles = {role: chain for chain, role in tc_map.items()}
    if any(len(chain) != 1 or chain == '_' for chain in (*pm_map, *tc_map)):
        raise ValueError('MaSIF requires single-character chain IDs other than underscore')
    if 'B' not in pm_roles:
        # The peptide mapper reads the third character. Reserve a nonexistent
        # middle ID when beta2m is absent; never accidentally include another chain.
        used = {chain.id for chain in pm_model}
        dummy = next((c for c in 'ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789'
                      if c not in used), None)
        if dummy is None:
            raise ValueError('No unused chain ID available for absent beta2m')
        pm_roles['B'] = dummy
    return (''.join(pm_roles[r] for r in 'ABC'), ''.join(tc_roles[r] for r in 'DE'))


def copy_surface_inputs(args, inputs):
    """Preserve complete PDB bytes, including hetero atoms and structural records."""
    shutil.copyfile(args.pmhc_pdb, inputs / 'pmhc.pdb')
    shutil.copyfile(args.tcr_pdb, inputs / 'tcr.pdb')


def write_json(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2, default=str) + '\n', encoding='utf-8')


def surface_signature(args, chains):
    return dict(pmhc_sha256=hashlib.sha256(args.pmhc_pdb.read_bytes()).hexdigest(),
                tcr_sha256=hashlib.sha256(args.tcr_pdb.read_bytes()).hexdigest(),
                pmhc_chains=chains[0][2], tcr_chains=chains[1][2],
                cdr3a_core=args.cdr3a_core, cdr3b_core=args.cdr3b_core,
                masif_source=str(args.masif_source), masif_python=str(args.masif_python),
                masif_tbb_malloc=str(args.masif_tbb_malloc),
                preprocessing_order='protonate_full_input_then_extract',
                surface_chain_ids=list(surface_chain_ids(chains)),
                # Include shared implementation content so modified pipelines cannot reuse stale arrays.
                scripts_sha256=hashlib.sha256(b''.join(p.read_bytes() for p in surface_scripts(args))).hexdigest())


def surface_scripts(args):
    base = args.masif_source / 'data_preparation_fpscore'
    return [base / name for name in ('01-test-pmhc_mesh_phch.py', '01-test-tcr_mesh_phch.py',
                                     '02-pep-resid_to_idx.py', '02-tcr-resid_to_idx.py',
                                     '03-pep-geo_datafile.py', '03-tcr-geo_datafile.py')]


def verify_surface_cache(args, chains):
    manifest = args.output_dir / 'surface/surface_manifest.json'
    if not manifest.is_file() or json.loads(manifest.read_text()) != surface_signature(args, chains):
        raise ValueError('No completed matching surface run found; generate with a new --output_dir '
                         '(old preprocessing orders cannot be reused)')


def prepare_surface(args, chains, logger):
    surface = args.output_dir / 'surface'
    manifest_path = surface / 'surface_manifest.json'
    signature = surface_signature(args, chains)
    if args.reuse_surface:
        verify_surface_cache(args, chains)
        return
    if surface.exists() and any(surface.iterdir()):
        raise ValueError(f'{surface} already contains a run; use --reuse-surface or a new --output_dir')
    surface.mkdir(parents=True, exist_ok=True)
    inputs = args.output_dir / 'inputs'
    inputs.mkdir(exist_ok=True)
    worker = inputs / 'masif_worker.py'
    worker.write_text(MASIF_WORKER)
    copy_surface_inputs(args, inputs)
    pm_chains, tc_chains = surface_chain_ids(chains)
    with (inputs / 'cdr3_core8.csv').open('w', newline='') as handle:
        writer = csv.writer(handle)
        writer.writerow(['pdb.id', 'cdr3b', 'cdr3a'])
        writer.writerow([args.sample_id + '_tcr', args.cdr3b_core, args.cdr3a_core])
    paths = {'MASIF_TMP_DIR':'tmp', 'MASIF_FP_PLY_DIR':'01-surfaces', 'MASIF_FP_PDB_DIR':'01-pdbs',
             'MASIF_FP_PRECOMP_DIR':'fp-precomputation', 'MASIF_RESID_IDX_DIR':'02-resid_idx',
             'MASIF_FP_DATAFILE_DIR':'03-fp_datafile', 'MASIF_FP_PYMOL_PLY_DIR':'03-pymol_ply'}
    lines = ['#!/bin/bash', 'set -euo pipefail', 'export LD_LIBRARY_PATH="${LD_LIBRARY_PATH:-}"',
             'export PYTHONPATH="${PYTHONPATH:-}"',
             'source ' + shlex.quote(str(args.masif_source.parent / 'setup_env.sh')),
             'export PYTHONDONTWRITEBYTECODE=1',
             'export PYTHONUNBUFFERED=1',
             'export PATH=' + shlex.quote(str(args.masif_python.parent)) + ':"$PATH"',
             'export CONDA_PREFIX=' + shlex.quote(str(args.masif_python.parent.parent)),
             'export OMP_NUM_THREADS=1', 'export OPENBLAS_NUM_THREADS=1']
    if args.masif_tbb_malloc and Path(args.masif_tbb_malloc).is_file():
        lines.append('export LD_PRELOAD=' + shlex.quote(str(args.masif_tbb_malloc)))
    for env_key, relative in paths.items():
        folder = surface / relative
        folder.mkdir(exist_ok=True)
        # MaSIF concatenates the datafile root directly with sample IDs.
        lines.append('export ' + env_key + '=' + shlex.quote(str(folder) + '/'))
    lines.append('export MASIF_CDR3_CSV=' + shlex.quote(str(inputs / 'cdr3_core8.csv')))
    software = args.masif_source.parent / 'software'
    pdb2pqr = software / 'pdb2pqr_env/bin/pdb2pqr'
    pdb2pqr_python = pdb2pqr.with_name('python')
    if pdb2pqr.is_file() and pdb2pqr_python.is_file():
        wrapper = inputs / 'pdb2pqr'
        wrapper.write_text('#!/bin/bash\nexec ' + shlex.join([str(pdb2pqr_python), str(pdb2pqr)]) + ' "$@"\n')
        wrapper.chmod(0o755)
        lines.append('export PDB2PQR_BIN=' + shlex.quote(str(wrapper)))
    pm_id, tc_id = args.sample_id + '_pmhc', args.sample_id + '_tcr'
    for script, script_args in zip(surface_scripts(args), (
        [str(inputs / 'pmhc.pdb'), pm_id, pm_chains],
        [str(inputs / 'tcr.pdb'), tc_id, tc_chains],
        [pm_id + '_' + pm_chains, 'fp_score'], [tc_id + '_' + tc_chains, 'fp_score'],
        [pm_id + '_' + pm_chains, 'fp_score'], [tc_id + '_' + tc_chains, 'fp_score'],
    )):
        lines.append('echo ' + shlex.quote('Running ' + script.name))
        lines.append(shlex.join([str(args.masif_python), '-W', 'ignore::FutureWarning',
                                str(worker), str(args.masif_source), str(script), *script_args]))
    launcher = inputs / 'run_surface.sh'
    launcher.write_text('\n'.join(lines) + '\n')
    log_path = args.output_dir / 'masif.log'
    logger.info('Preparing surfaces in immuno_masif; detailed log: %s', log_path)
    # Run in our own writable directory; all modules/scripts use absolute source paths.
    with log_path.open('w') as log:
        process = subprocess.Popen(['bash', str(launcher)], cwd=inputs, stdout=log,
                                   stderr=subprocess.STDOUT, start_new_session=True)
        deadline = time.monotonic() + args.masif_timeout
        try:
            while True:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise RuntimeError(f'MaSIF exceeded --masif_timeout; see {log_path}')
                try:
                    status = process.wait(timeout=min(30, remaining))
                    break
                except subprocess.TimeoutExpired:
                    logger.info('MaSIF preprocessing is running; see %s', log_path)
        except BaseException:
            try:
                os.killpg(process.pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
            try:
                process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                os.killpg(process.pid, signal.SIGKILL)
                process.wait()
            raise
    if status:
        tail = '\n'.join(log_path.read_text(errors='replace').splitlines()[-18:])
        raise RuntimeError(f'MaSIF failed (exit {status}); see {log_path}\n{tail}')
    validate_surface(args, chains)
    write_json(manifest_path, signature)


def validate_surface(args, chain_selection):
    import numpy as np
    from Bio.PDB import PDBParser
    from Bio.SeqUtils import seq1
    report = {}
    pm_chains, tc_chains = surface_chain_ids(chain_selection)
    # The upstream CDR3 mapper uses local alignment and PDB residue indexing.
    # Confirm its actual residue choices, including insertion codes and gaps.
    for kind, prefix, chains, expected in (
        ('pmhc', 'p1', pm_chains, args.epitope),
        ('tcr', 'p2', tc_chains, args.cdr3a_core + args.cdr3b_core),
    ):
        sample = args.sample_id + '_' + kind
        surface = args.output_dir / 'surface'
        mapping = np.load(surface / '02-resid_idx' / f'{sample}_{prefix}_idx.npy',
                          allow_pickle=True).item()
        model = PDBParser(QUIET=True).get_structure(
            sample, surface / '01-pdbs' / f'{sample}_{chains}.pdb')[0]
        residues, valid_residues, missing = [], [], []
        for key, vertex in mapping.items():
            chain, residue_id = key.split('|', 1)
            letter = seq1(model[chain][ast.literal_eval(residue_id)].resname)
            residues.append(letter)
            if vertex is None:
                missing.append(dict(residue=key, amino_acid=letter,
                                    reason='No surface vertex within the upstream 5-Angstrom cutoff'))
            else:
                valid_residues.append(letter)
        selected = ''.join(residues)
        if selected != expected:
            raise ValueError(f'MaSIF {prefix} residue mapping selected {selected}, expected {expected}; '
                             'check chain breaks and CDR3 alignment in the shared mapper')
        report[prefix + '_center_sequence'] = selected
        if not valid_residues:
            raise ValueError(f'MaSIF found no surface centers for {prefix}')
        # The upstream exporter skips buried residues without a nearby surface
        # vertex. Preserve that behavior; ITaylor's original loader pads patches.
        report[prefix + '_valid_center_sequence'] = ''.join(valid_residues)
        report[prefix + '_missing_centers'] = missing
    for folder, prefix in ((args.pmhc_masif_dir, 'p1'), (args.tcr_masif_dir, 'p2')):
        expected = len(report[prefix + '_valid_center_sequence'])
        for file in original.required_masif_files(folder, prefix):
            array = np.load(file, allow_pickle=False)
            if array.shape != (expected, 200) or not np.isfinite(array).all():
                raise ValueError(f'Invalid MaSIF array {file}: expected finite ({expected}, 200), got {array.shape}')
            if file.name.endswith('_mask.npy') and not (array.sum(axis=1) > 0).all():
                raise ValueError(f'Empty surface patch in {file}')
            report[str(file.relative_to(args.output_dir))] = dict(shape=list(array.shape), finite=True)
    write_json(args.output_dir / 'surface_validation.json', report)


def normalize_args(args):
    if sum(bool(x) for x in (args.preflight_only, args.prepare_only, args.resolve_only)) > 1:
        raise ValueError('Choose only one of --preflight-only, --prepare-only, --resolve-only')
    if not args.pmhc_pdb:
        raise ValueError('--pmhc_pdb is required (structures are required in both sequence input modes)')
    if not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9.-]*', args.sample_id):
        raise ValueError('--sample_id must contain only letters, numbers, dash and dot (no underscores)')
    args.tcr_pdb = args.tcr_pdb or args.pmhc_pdb
    for name in ('pmhc_pdb', 'tcr_pdb', 'masif_source', 'masif_python', 'hla_summary', 'output_dir'):
        setattr(args, name, original.resolve_path(getattr(args, name)))
    if args.stitchr_data_dir:
        args.stitchr_data_dir = original.resolve_path(args.stitchr_data_dir)
    if args.masif_tbb_malloc:
        args.masif_tbb_malloc = original.resolve_path(args.masif_tbb_malloc)
    if not math.isfinite(args.masif_timeout) or args.masif_timeout <= 0:
        raise ValueError('--masif_timeout must be positive and finite')
    for file in (args.pmhc_pdb, args.tcr_pdb):
        if not file.is_file():
            raise ValueError(f'Input file missing: {file}')
    if args.pmhc_masif_dir or args.tcr_masif_dir:
        raise ValueError('Use --reuse-surface with --output_dir to reuse PDB-derived features')
    args.pmhc_masif_dir = args.output_dir / 'surface/03-fp_datafile' / (args.sample_id + '_pmhc')
    args.tcr_masif_dir = args.output_dir / 'surface/03-fp_datafile' / (args.sample_id + '_tcr')
    return original.normalize_args(args, resolve_inputs=False)


def main(argv=None):
    logger = original.configure_logger()
    try:
        args = normalize_args(parse_args(argv))
        annotations = resolve_sequences(args)
        chains = resolve_chains(args)
        if not args.resolve_only:
            for path in [args.masif_python, args.masif_source.parent / 'setup_env.sh', *surface_scripts(args)]:
                if not path.is_file():
                    raise ValueError(f'MaSIF dependency missing: {path}')
        if not (args.prepare_only or args.resolve_only):
            generated = set(original.required_masif_files(args.pmhc_masif_dir, 'p1') +
                            original.required_masif_files(args.tcr_masif_dir, 'p2'))
            errors = [e for e in original.preflight(args)
                      if e not in {f'Missing required file: {p}' for p in generated}]
            if errors:
                raise ValueError('\n'.join(errors))
        if args.reuse_surface and not (args.preflight_only or args.resolve_only):
            verify_surface_cache(args, chains)
        args.output_dir.mkdir(parents=True, exist_ok=True)
        resolved = {key:getattr(args, key) for key in (*SEQUENCE_FIELDS, 'hla_allele', 'cdr3a_core', 'cdr3b_core')}
        resolved.update(pmhc_chains=chains[0][2], tcr_chains=chains[1][2], stitchr=annotations,
                        main_python=sys.executable, masif_python=str(args.masif_python),
                        surface_chain_ids=list(surface_chain_ids(chains)),
                        preprocessing_order='protonate_full_input_then_extract')
        write_json(args.output_dir / 'resolved_inputs.json', resolved)
        logger.info('Resolved HLA=%s; TCR lengths=%d/%d; CDR3=%s/%s; surface cores=%s/%s',
                    args.hla_allele, len(args.tcra), len(args.tcrb), args.cdr3a, args.cdr3b,
                    args.cdr3a_core, args.cdr3b_core)
        logger.info('PDB chain mappings: pHLA=%s, TCR=%s', chains[0][2], chains[1][2])
        if args.preflight_only or args.resolve_only:
            logger.info('Input validation passed; no surfaces or prediction computed.')
            return 0
        prepare_surface(args, chains, logger)
        validate_surface(args, chains)
        if args.prepare_only:
            logger.info('Surface preparation passed: %s', args.output_dir / 'surface/03-fp_datafile')
            return 0
        errors = original.preflight(args)
        if errors:
            raise ValueError('\n'.join(errors))
        details = original.run(args, return_details=True)
        probability = details['fusion_prob']
        if not math.isfinite(probability) or not 0 <= probability <= 1:
            raise ValueError(f'Invalid fusion probability: {probability}')
        original.core.pd.DataFrame([details['meta_features']],
            columns=details['meta_feature_order']).to_csv(args.output_dir / 'meta_features.csv', index=False)
        dope = args.phla_dope_per_res
        if dope is None:
            quality_params = original.core.pd.read_csv(
                original.CALIB_DIR / 'structure_zscore_params.csv').set_index('feature')
            dope = (float(quality_params.loc['phla_dope_per_res', 'mean'])
                    - float(quality_params.loc['phla_dope_per_res', 'std']))
        write_json(args.output_dir / 'prediction.json', dict(**details,
                   sample_id=args.sample_id, seq_model_dir=args.seq_model_dir,
                   surf_model_dir=args.surf_model_dir, seq_device=args.seq_device,
                   surf_device=args.surf_device, phla_dope_per_res=dope,
                   phla_dope_per_res_default_used=args.phla_dope_per_res is None,
                   tcr_lddt=args.tcr_lddt, tcr_ptm=args.tcr_ptm, tcr_iptm=args.tcr_iptm))
        logger.info('Sequence probability: raw=%.8f, calibrated=%.8f',
                    details['sequence_prob'], details['seq_cal_prob'])
        logger.info('Surface probability: raw=%.8f, calibrated=%.8f',
                    details['surface_prob'], details['surf_cal_prob'])
        logger.info('Saved %d meta features, gate and alpha to %s',
                    len(details['meta_features']), args.output_dir / 'prediction.json')
        print(f'fusion_prob={probability:.8f}')
        return 0
    except KeyboardInterrupt:
        logger.info('Interrupted; MaSIF child processes have been stopped.')
        return 130
    except (ValueError, OSError, RuntimeError, ImportError) as exc:
        logger.error('%s', exc)
        return 2


if __name__ == '__main__':
    raise SystemExit(main())
