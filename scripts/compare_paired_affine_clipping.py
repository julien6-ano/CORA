#!/usr/bin/env python3
"""Fair matched-target comparison including common physical support."""
import argparse, glob, hashlib, json
from collections import defaultdict
from pathlib import Path
import numpy as np


def digest(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def main():
 p=argparse.ArgumentParser();p.add_argument('--paired-rows',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
 paired=json.loads(a.paired_rows.read_text()); lookup={(r['context'],r['seed'],r['access']):r for r in paired}
 if len(lookup)!=344:raise ValueError('Expected 344 unique views')
 seen=set(); groups=defaultdict(list)
 for sp in glob.glob('outputs/prospective_grid5000/cora-prospective-final-*/remote/output/brasier/*/*/*/scene.json'):
  path=Path(sp);scene=json.loads(path.read_text());key=(scene['context'],scene['scene_seed'],scene['metadata']['access']); old=json.loads((path.parent/'result.json').read_text())['selection']['affine']['intervals']
  if key not in lookup or key in seen:raise ValueError('Unexpected scene')
  seen.add(key); v=lookup[key]; target_maps={method:{r['target']:r for r in v['decisions'][method]['intervals']} for method in ('hoeffding','bernstein')}
  for item in old:
   t=item['target']
   if t==scene['baseline'] or not item['identifiable']:continue
   oldlo=max(item['lower'],-1-scene['costs'][t]);oldhi=min(item['upper'],1-scene['costs'][t])
   if oldhi<oldlo:raise ValueError('Empty historical interval after physical clipping')
   row={'context':key[0],'access':key[2],'seed':key[1],'target':t,'historical_clipped_width':oldhi-oldlo}
   for method,mapping in target_maps.items():
    z=mapping[t]
    if not z['identifiable']:raise ValueError('Mismatched identifiable targets')
    row[method+'_width']=z['upper']-z['lower']
   groups[(key[0],key[2])].append(row)
 if seen!=set(lookup):raise ValueError('Missing views')
 summary=[]
 for (context,access), rows in sorted(groups.items()):
  record={'context':context,'access':access,'scene_target_pairs':len(rows),'historical_clipped_mean_width':float(np.mean([r['historical_clipped_width'] for r in rows]))}
  for method in ('hoeffding','bernstein'):
   diff=np.array([r[method+'_width']-r['historical_clipped_width'] for r in rows]);record[method]={'mean_width_difference':float(diff.mean()),'n_narrower':int(np.sum(diff < -1e-8)),'n_equal':int(np.sum(abs(diff)<=1e-8)),'n_wider':int(np.sum(diff>1e-8))}
  summary.append(record)
 a.output.parent.mkdir(parents=True,exist_ok=True)
 with a.output.open('x') as out:json.dump({'source_paired_rows_sha256':digest(a.paired_rows),'script_sha256':digest(Path(__file__)),'summary':summary},out,indent=2,allow_nan=False);out.write('\n')
 print(json.dumps(summary,indent=2))
if __name__=='__main__':main()
