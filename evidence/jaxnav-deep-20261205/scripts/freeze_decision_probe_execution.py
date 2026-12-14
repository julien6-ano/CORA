#!/usr/bin/env python3
"""Seal the implementation and fixed designs before resource-pilot observation."""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
from run_decision_probe_campaign import source_hashes,digest,ROOT

p=argparse.ArgumentParser(description=__doc__)
p.add_argument('--output',required=True,type=Path)
a=p.parse_args()
if a.output.exists(): raise ValueError('Refusing to overwrite an existing seal')
protocol=ROOT/'configs/decision_probe_plans_v2.json'
o={'format':'cora-decision-execution-seal-v1','stage':'before resource pilot and independent assessment',
   'created_utc':datetime.now(timezone.utc).isoformat(),'protocol':str(protocol.relative_to(ROOT)),
   'protocol_sha256':digest(protocol),'source_hashes':source_hashes(),
   'assessment_seeds':[],
   'assessment_rule':'After resource pilot, select sample size on resource estimates alone and seal separate fresh seeds before assessment; do not choose based on scientific outcomes.'}
a.output.parent.mkdir(parents=True,exist_ok=True)
a.output.write_text(json.dumps(o,indent=2)+'\n')
print(json.dumps({'seal':str(a.output),'sha256':digest(a.output),'sources':len(o['source_hashes'])}))
