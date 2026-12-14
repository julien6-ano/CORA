#!/usr/bin/env python3
"""Create a separate clarification of a completed BRASIER incident report.

Does not modify the source report, scheduler state, analyses or sealed scripts.
"""
from __future__ import annotations
import argparse,hashlib
from pathlib import Path

ROOT=Path('/home/jsoule/Documents/CORA')
RUN=ROOT/'outputs/brasier-external-recovery-orchestrator-20261205'
EXPECTED_MARKER='Analyses completed after metadata reconstruction and replay audit; original OAR jobs remain failed.'
TITLE='# Comparaison externe indépendante BRASIER\n'


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--input',type=Path,default=RUN/'rapport.md')
    p.add_argument('--output',type=Path,default=RUN/'rapport-clarifie.md')
    p.add_argument('--complete-marker',type=Path,default=RUN/'complete')
    args=p.parse_args()
    if args.input.resolve()==args.output.resolve():raise ValueError('Refusing to overwrite source report')
    marker=args.complete_marker.read_text().strip()
    if marker!=EXPECTED_MARKER:raise ValueError('Expected completed post-incident analysis marker')
    raw=args.input.read_bytes();text=raw.decode('utf-8')
    if not text.startswith(TITLE) or '**Incident et récupération.**' not in text:
        raise ValueError('Unexpected or incomplete incident report')
    source_hash=hashlib.sha256(raw).hexdigest()
    clarification=(
        '\n**Portée des résultats CORA.** Les gains et regrets attribués à CORA dans ce rapport '
        'évaluent les organisations proposées par `suggested_index` : ce sont des propositions '
        'conditionnelles aux hypothèses déclarées, notamment à H3 supposée. Dans les calculs utilisés, '
        '`assumptions_established=False` ; l’interface conserve `selected_index` au statu quo et '
        '`adoption_authorized=False` (également exposé comme `authorized=False` par le sélecteur). '
        'Les performances présentées décrivent donc les déploiements hypothétiques de ces propositions, '
        'pas des adoptions autorisées par cette interface.\n\n'
        f'Rapport source inchangé : SHA-256 `{source_hash}`.\n')
    result=TITLE+clarification+text[len(TITLE):]
    if hashlib.sha256(args.input.read_bytes()).hexdigest()!=source_hash:
        raise ValueError('Source report changed during preparation')
    with args.output.open('x',encoding='utf-8') as out:
        out.write(result)
    print(f'Clarified report created without overwriting: {args.output}')


if __name__=='__main__':main()
