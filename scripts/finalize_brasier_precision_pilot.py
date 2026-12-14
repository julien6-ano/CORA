#!/usr/bin/env python3
"""Refresh ledger/quota and write the precision pilot feasibility diagnostic."""
from datetime import datetime, timezone
import hashlib, json
from pathlib import Path
from prospective_grid5000 import remaining_final_budget, quota
from report_brasier_precision_feasibility import assess, DEFAULT_RULE
ROOT=Path(__file__).resolve().parents[1]
RUN=ROOT/'outputs/brasier-precision-prefix-grid5000-20261205'
ledger=remaining_final_budget(); disk=quota(1,1)
audit=RUN/'audit.json'
result=assess(json.loads(DEFAULT_RULE.read_text()),json.loads(audit.read_text()),ledger,disk['available_bytes_personal'])
result['input_sha256']={'rule':hashlib.sha256(DEFAULT_RULE.read_bytes()).hexdigest(),'audit':hashlib.sha256(audit.read_bytes()).hexdigest()}
result['measured_utc']=datetime.now(timezone.utc).isoformat();result['quota_raw']=disk
out=RUN/'feasibility-final.json';temp=out.with_suffix('.tmp');temp.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n');temp.replace(out)
print(json.dumps({'feasibility':str(out),'resources':result['resources'],'noise':result['noise']},indent=2))
