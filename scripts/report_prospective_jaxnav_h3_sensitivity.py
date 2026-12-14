#!/usr/bin/env python3
"""Post-evaluation finite-catalogue H3 audit for the JaxNav sensitivity grid.

Reuses the archived minimax residuals, not for selection; applies the same
numerical tolerance as the frozen diagnose_h3 implementation to each eta.
"""
from collections import Counter, defaultdict
from pathlib import Path
import hashlib
import json

ROOT = Path(__file__).resolve().parents[1]
output = ROOT/'outputs/prospective_grid5000/final-20261205-sensitivity-jaxnav'
protocol = json.loads((output/'protocol.json').read_text())
completed = json.loads((output/'completed.json').read_text())
if completed['status'] != 'complete':
    raise SystemExit('Sensitivity calculation incomplete')
paths=sorted(ROOT.glob('outputs/prospective_grid5000/cora-prospective-final-20261205-s*/remote/output/jaxnav/*/*/*/result.json'))
if len(paths)!=344:
    raise SystemExit(f'Expected 344 results, got {len(paths)}')
groups=defaultdict(Counter)
for path in paths:
    e=json.loads(path.read_text())['evaluation']
    d=e['H3_diagnostic']
    if d['reference_minimax_residual'] is None or d['maximum_reference_radius'] != 0:
        raise ValueError(f'Exact recorded-scene reference needed: {path}')
    residual=d['reference_minimax_residual']
    for multiplier in protocol['eta_multipliers']:
        bound=d['declared_bound']*multiplier
        tolerance=1e-8*(1.+residual+bound)
        status='compatible' if residual <= bound+tolerance else 'violation'
        groups[(e['context'],e['access'],multiplier)][status]+=1
rows=[{'context':k[0], 'access':k[1], 'eta_factor':k[2], 'counts':dict(v)} for k,v in sorted(groups.items())]
target=output/'h3_diagnostic_summary.json'
if target.exists():
    raise SystemExit('Refusing to overwrite diagnostic')
target.write_text(json.dumps({'status':'post-hoc finite-catalogue diagnostic; not general validation of H3',
 'source':'archived minimax residuals; observation/reference rounding and LP numerical tolerances apply',
 'protocol_sha256':hashlib.sha256((output/'protocol.json').read_bytes()).hexdigest(),
 'script_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(), 'groups':rows},indent=2)+'\n')
print(json.dumps(rows,indent=2))
