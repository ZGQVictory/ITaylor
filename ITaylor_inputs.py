#!/usr/bin/env python3
"""Shared human HLA/TCR input resolution for both single-sample predictors."""
from __future__ import annotations

import csv
from pathlib import Path
import re
import sys
import warnings

ROOT = Path(__file__).resolve().parent

def clean_sequence(value, label):
    seq = re.sub(r'\s+', '', value or '').upper()
    if not seq or set(seq) - set('ACDEFGHIKLMNPQRSTVWY'):
        raise ValueError(f'{label}: supply a nonempty amino acid sequence using the standard 20 letters')
    return seq


def canonical_hla(value):
    value = re.sub(r'\s+', '', value).upper()
    if value.startswith('HLA-'):
        value = value[4:]
    # Accept A0201, A*0201, A02:01 and A*02:01, preserving higher resolution.
    match = re.fullmatch(r'([ABC])\*?(\d{2,3}):(\d{2,3}(?::\d{2,3})*[NLSQ]?)', value)
    if match:
        return f'HLA-{match[1]}*{match[2]}:{match[3]}'
    match = re.fullmatch(r'([ABC])\*?(\d{2})(\d{2})', value)
    if match:
        return f'HLA-{match[1]}*{match[2]}:{match[3]}'
    raise ValueError(f'Invalid class-I HLA allele: {value}; use e.g. HLA-A*02:01')


def resolve_hla(args):
    if args.hla_allele:
        args.hla_allele = canonical_hla(args.hla_allele)
    if args.hla_sequence and args.hla_allele:
        args.hla_sequence = clean_sequence(args.hla_sequence, 'HLA')
        return
    if not args.hla_summary.is_file():
        raise ValueError(f'HLA summary missing: {args.hla_summary}; supply both --hla_allele and --hla_sequence')
    with args.hla_summary.open(encoding='utf-8-sig', newline='') as handle:
        rows = list(csv.DictReader(handle))
    if args.hla_sequence:
        args.hla_sequence = clean_sequence(args.hla_sequence, 'HLA')
        if not args.hla_allele:
            matches = {r['hla_allele'] for r in rows if r['hla_alpha123_mature'] == args.hla_sequence}
            if len(matches) != 1:
                raise ValueError('HLA sequence has no unique allele match; also supply --hla_allele for similarity features')
            args.hla_allele = matches.pop()
    else:
        if not args.hla_allele:
            raise ValueError('Supply --hla_sequence or --hla_allele')
        matches = {r['hla_alpha123_mature'] for r in rows if r['hla_allele'] == args.hla_allele}
        if len(matches) != 1:
            raise ValueError(f'{args.hla_allele} not uniquely found in {args.hla_summary}; supply --hla_sequence')
        args.hla_sequence = clean_sequence(matches.pop(), 'HLA')


def stitch_chain(v, j, cdr3, data_dir=None):
    """Use installed stitchr in the main environment; exclude leader and constant."""
    try:
        from Stitchr import stitchr, stitchrfunctions as fxn
    except ImportError as exc:
        raise ValueError('Install stitchr in pmhc-III to use V/J/CDR3 input') from exc
    if data_dir is None and (ROOT / 'data/stitchr_reference/HUMAN/TRA.fasta').is_file():
        data_dir = ROOT / 'data/stitchr_reference'
    previous = fxn.data_dir
    try:
        if data_dir:
            fxn.data_dir = str(data_dir)
        # Use the installed codon table even when the species reference is local.
        codon_path = str(Path(previous) / 'kazusa/HUMAN.txt')
        if not (Path(fxn.data_dir) / 'HUMAN/TRA.fasta').is_file():
            raise ValueError('stitchr HUMAN data missing: run stitchrdl -s HUMAN in pmhc-III, '
                             'or provide --stitchr_data_dir with HUMAN/TRA.fasta and TRB.fasta')
        inputs = dict(v=v.upper(), j=j.upper(), cdr3=cdr3, species='HUMAN', c='', l='', aa='',
                      name='', seamless=False, **{'5_prime_seq': '', '3_prime_seq': ''},
                      extra_genes=False, preferred_alleles_path='', mode='AA',
                      codon_usage_path=codon_path, j_warning_threshold=3, skip_c_checks=False,
                      skip_n_checks=False, no_leader=True, suppress_warnings=False)
        inputs, chain = fxn.sort_input(inputs)
        reference, functionality, partial = fxn.get_ref_data(chain, list(fxn.regions.values()), 'HUMAN')
        motifs, low_confidence = fxn.get_j_motifs('HUMAN')
        with warnings.catch_warnings(record=True) as caught:
            result = stitchr.stitch(inputs, reference, functionality, partial,
                                    fxn.get_optimal_codons(codon_path, 'HUMAN'), 3, {},
                                    fxn.get_c_motifs('HUMAN'), motifs, low_confidence)
        for item in caught:
            print(f'stitchr: {item.message}', file=sys.stderr)
        # stitchr records the exact constant-region nucleotides after frame tidying.
        # The J/C boundary can split a codon (notably human TRB's final E).
        # Training TRA excludes the crossing codon; TRB includes it. Match that
        # convention rather than adding an alpha constant-region residue.
        boundary = len(result['stitched_nt']) - len(result['seqs']['c'])
        end = ((boundary + (2 if chain == 'TRB' else 0)) // 3) * 3
        variable_nt = result['stitched_nt'][:end]
        variable = clean_sequence(fxn.translate_nt(variable_nt), f'{chain} stitched variable region')
        if cdr3 not in variable:
            raise ValueError(f'stitchr {chain} output does not contain the supplied CDR3')
        return variable, dict(used=result['used'], warnings=[str(w.message) for w in caught])
    finally:
        fxn.data_dir = previous


def annotate_tcr(sequence, chain):
    """Identify IMGT variable domain and inclusive CDR3 (C104 through F118)."""
    try:
        from anarci import anarci
    except ImportError as exc:
        raise ValueError('ANARCI is required to infer CDR3 from full TCR sequences; supply --cdr3a/--cdr3b') from exc
    numbering, details, _ = anarci(
        [(chain, sequence)], scheme='imgt', allowed_species=['human'], allow={chain},
        hmmerpath=str(Path(sys.executable).parent), ncpu=1)
    domains = numbering[0]
    if not domains or len(domains) != 1 or details[0][0]['chain_type'] != chain:
        raise ValueError(f'Cannot identify one human TCR {chain} variable domain; check sequence and CDR3 input')
    numbered, start, end = domains[0]
    cdr3 = ''.join(aa for (pos, _), aa in numbered if 104 <= pos <= 118 and aa != '-')
    # Training TRB includes the codon crossing the J/C boundary, which ANARCI's
    # numbered domain normally excludes. Preserve its E when supplied.
    stop = end + 1
    if chain == 'B' and sequence[stop:stop + 1] == 'E':
        stop += 1
    return sequence[start:stop], clean_sequence(cdr3, f'{chain} inferred CDR3')


def resolve_sequences(args, *, surface_cores=True):
    args.epitope = clean_sequence(args.epitope, 'peptide')
    if surface_cores and len(args.epitope) > 13:
        raise ValueError('Surface model accepts at most 13 peptide residues; longer peptides would be truncated')
    resolve_hla(args)
    annotations = {}
    for suffix, chain, v_key, j_key in (('a', 'A', 'trav', 'traj'), ('b', 'B', 'trbv', 'trbj')):
        seq_key, cdr_key = 'tcr' + suffix, 'cdr3' + suffix
        seq, cdr = getattr(args, seq_key), getattr(args, cdr_key)
        v, j = getattr(args, v_key), getattr(args, j_key)
        if cdr:
            cdr = clean_sequence(cdr, cdr_key)
        if not seq:
            if not all((v, j, cdr)):
                raise ValueError(f'Supply --{seq_key} or all of --{cdr_key}, --{v_key}, --{j_key}')
            if not v.upper().startswith('TR' + chain + 'V') or not j.upper().startswith('TR' + chain + 'J'):
                raise ValueError(f'Incorrect V/J locus for TCR {chain}: {v}, {j}')
            seq, annotations[seq_key] = stitch_chain(v, j, cdr, args.stitchr_data_dir)
        else:
            seq = clean_sequence(seq, seq_key)
            if v or j:
                raise ValueError(f'Choose --{seq_key} or V/J reconstruction for that chain')
        if not cdr or len(seq) > (127 if suffix == 'a' else 130):
            seq, inferred = annotate_tcr(seq, chain)
            if cdr and cdr != inferred:
                raise ValueError(f'{cdr_key} disagrees with the annotated variable domain ({inferred})')
            cdr = inferred
        if cdr not in seq or not cdr.startswith('C') or cdr[-1] not in 'FW':
            raise ValueError(f'{cdr_key} must be an inclusive C...F/W sequence present in --{seq_key}')
        if len(seq) > (127 if suffix == 'a' else 130):
            raise ValueError(f'{seq_key} variable region exceeds model length limit')
        setattr(args, seq_key, seq)
        setattr(args, cdr_key, cdr)
        if not surface_cores:
            continue
        core = getattr(args, cdr_key + '_core')
        core = clean_sequence(core, cdr_key + '_core') if core else cdr[max(0, (len(cdr) - 8) // 2):][:8]
        if len(core) != min(8, len(cdr)) or core not in cdr:
            raise ValueError(f'{cdr_key}_core must be a contiguous centered-length core within CDR3 (8 aa normally)')
        setattr(args, seq_key, seq)
        setattr(args, cdr_key, cdr)
        setattr(args, cdr_key + '_core', core)
    return annotations


