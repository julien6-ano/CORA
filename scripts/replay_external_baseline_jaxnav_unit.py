#!/usr/bin/env python3
"""Reproduce the first sealed JaxNav scene from its execution snapshot.

This independent post-freeze verifier does not modify the campaign. It checks
archive and seal fingerprints, extracted source integrity through the frozen
runner, complete original/replay manifests and physical returns and selections
at 1e-6 absolute tolerance. The first seed is fixed by the sealed seed order.
"""
from __future__ import annotations
import argparse,hashlib,json,os,subprocess,sys,tarfile
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]

def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--campaign',required=True,type=Path);p.add_argument('--output',required=True,type=Path);p.add_argument('--original',type=Path,help='Optional independently retrieved first unit');a=p.parse_args()
 campaign=a.campaign.resolve(strict=True);state=json.loads((campaign/'state.json').read_text());archive=campaign/'snapshot.tar.gz';seal=ROOT/state['seal']
 if sha(archive)!=state['snapshot_sha256'] or sha(seal)!=state['seal_sha256']:raise ValueError('Snapshot or seal hash mismatch')
 control=json.loads(seal.read_text());seed=control['assessment_seeds'][0]
 matches=[]
 if a.original is not None:
  matches=[a.original.resolve(strict=True)]
 else:
  for status in (campaign/'retrieved').rglob('status.json'):
   s=json.loads(status.read_text())
   if s.get('seed')==seed and s.get('domain')=='jaxnav':matches.append(status.parent)
 if len(matches)!=1:raise ValueError(f'Expected exactly one retrieved unit for first seed {seed}, found {len(matches)}')
 original=matches[0];status=json.loads((original/'status.json').read_text())
 if status.get('seed')!=seed or status.get('domain')!='jaxnav' or status['status']!='complete' or status['seal_sha256']!=state['seal_sha256'] or status['protocol_sha256']!=state['protocol_sha256'] or status.get('source_integrity_after_execution')!='verified':raise ValueError('Original status or seal invalid')
 manifest=json.loads((original/'manifest.json').read_text())
 for name,value in manifest['files'].items():
  target=(original/name).resolve(strict=True)
  if not target.is_relative_to(original.resolve()) or sha(target)!=value:raise ValueError('Original manifest mismatch: '+name)
 output=a.output.resolve()
 if output.exists():raise ValueError('Refusing to overwrite replay')
 output.mkdir(parents=True);snapshot=output/'snapshot';snapshot.mkdir()
 with tarfile.open(archive,'r:gz') as f:f.extractall(snapshot,filter='data')
 frozen_seal=snapshot/state['seal']
 if sha(frozen_seal)!=state['seal_sha256']:raise ValueError('Extracted seal mismatch')
 env=os.environ.copy();env['PYTHONPATH']=os.pathsep.join((str(snapshot/'src'),str(snapshot/'third_party/JaxMARL')));env['OPENBLAS_NUM_THREADS']='1';env['OMP_NUM_THREADS']='1';env['JAX_PLATFORM_NAME']='cpu'
 python=ROOT/'.venv/bin/python';replay=output/'unit';runner=snapshot/'scripts/run_decision_probe_campaign.py'
 cmd=[str(python),str(runner),'--seal',str(frozen_seal),'--stage','assessment','--domain','jaxnav','--seed',str(seed),'--output',str(replay)]
 with (output/'replay.log').open('w') as log:
  result=subprocess.run(cmd,cwd=snapshot,env=env,stdout=log,stderr=subprocess.STDOUT)
 if result.returncode:raise RuntimeError('Snapshot replay failed; see '+str(output/'replay.log'))
 checker=ROOT/'scripts/check_decision_probe_replay.py';comparison=output/'comparison.json'
 compare=[str(python),str(checker),'--domain','jaxnav','--seed',str(seed),'--original',str(original),'--replay',str(replay),'--output',str(comparison)]
 with (output/'comparison.log').open('w') as log:
  result=subprocess.run(compare,cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT)
 if result.returncode:raise RuntimeError('Comparison failed; see '+str(output/'comparison.log'))
 report=json.loads(comparison.read_text());report.update({'snapshot_sha256':state['snapshot_sha256'],'replay_driver_sha256':sha(Path(__file__)),'scope':'Same deterministic scene and fixed observations; comparison verifies physical rollouts, reference values and previously fixed selectors; it does not independently replay external-baseline selections.'});comparison.write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
 print(json.dumps({'seed':seed,'within_tolerance':report['within_tolerance'],'comparison':str(comparison)}))
 if not report['within_tolerance']:raise SystemExit(1)
if __name__=='__main__':main()
