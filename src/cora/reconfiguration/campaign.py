"""Frozen augmentation experiments; independent final assessment fails closed."""
import argparse
from pathlib import Path
import shutil
import sys
from cora.server.storage import ROOT,SCHEMA,atomic_json,read_json,identity,sources_identity,run_id,now,lock,append_json,export_bundle
from .protocols import staged,validate_config,expected_results,work_items,resource_counts


def check_seeds(config,output):
    existing=set();own=config['version']
    def visit(data):
        if isinstance(data,dict):
            for key,value in data.items():
                if key in ('seeds','pilot_seeds','physical_seeds') and isinstance(value,list):existing.update(s for s in value if type(s) is int)
                else:visit(value)
        elif isinstance(data,list):
            for value in data:visit(value)
    for p in (ROOT/'configs').rglob('*.json'):
        data=read_json(p)
        if data.get('version')==own:continue
        visit(data)
    for base in (ROOT/'outputs',ROOT/'outputs/server_runs'):
        for p in base.glob('*/run_manifest.json'):
            if p.parent.resolve()==Path(output).resolve():continue
            visit(read_json(p).get('config',{}))
    selected={s for p in config['profiles'] for s in p['seeds']}
    if existing&selected:raise ValueError('Independent seed cohort overlaps historical/reserved data: '+str(sorted(existing&selected)[:10]))


def final_gate(review,source_hashes,config=None):
    if not review:raise ValueError('External novelty review absent; final assessment is suspended')
    r=read_json(review)
    if r.get('decision')!='proceed_to_independent_assessment' or not r.get('external_review_received') or not r.get('reviewer_expertise'):
        raise ValueError('Substantive external priority review has not passed')
    expected=identity({'sources':source_hashes,'protocol':config})
    if r.get('source_protocol_fingerprint')!=expected:raise ValueError('External review does not cover these sources/protocol')
    if not r.get('substantive_difference') or len(r.get('primary_sources',[]))<3 or not r.get('technical_validation'):
        raise ValueError('Substantive difference, sources and technical verification required')
    pilot=r.get('pilot_output')
    if not pilot:raise ValueError('A matching measured resource pilot is required')
    m=read_json(Path(pilot)/'run_manifest.json');measurement=read_json(Path(pilot)/'pilot_measurement.json')
    from cora.server.storage import inventory
    if not inventory(pilot)['complete'] or read_json(Path(pilot)/'status.json')['state']!='completed':raise ValueError('Pilot incomplete')
    if m['stage']!='pilot' or m['source_hashes']!=source_hashes or m['config']['pilot_target_config']!=config:
        raise ValueError('Pilot does not match final scientific sources/config')
    if not measurement.get('within_final_core_hour_cap') or not r.get('storage_capacity_verified'):
        raise ValueError('Measured time/storage feasibility not approved; do not reduce protocol silently')
    return r


def prepare(output,config,stage,review=None):
    output=Path(output).resolve();run_id(output.name);validate_config(config)
    if output==ROOT or any(output.is_relative_to(ROOT/p) for p in ('src','tests','configs','scripts','paper','third_party')):raise ValueError('Output must be outside source directories')
    hashes=sources_identity();resolved=staged(config,stage)
    fingerprint=identity({'config':resolved,'sources':hashes,'backend':'cpu','schema':SCHEMA})
    if (output/'run_manifest.json').exists():
        m=read_json(output/'run_manifest.json')
        if m['fingerprint']!=fingerprint or m['run_id']!=output.name:raise ValueError('Frozen sources/config changed; use a new RUN_ID')
        return output
    gate=final_gate(review,hashes,config) if stage=='final' else {'decision':'technical_only','external_review_received':False}
    check_seeds(resolved,output)
    if output.exists() and any(output.iterdir()):raise ValueError('Unrecognized nonempty output')
    output.mkdir(parents=True,exist_ok=True)
    for name in hashes:
        dest=output/'sources'/name;dest.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(ROOT/name,dest)
    atomic_json(output/'run_manifest.json',{'schema_version':SCHEMA,'run_id':output.name,'config':resolved,'fingerprint':fingerprint,
        'backend':'cpu','source_hashes':hashes,'expected_results':expected_results(resolved),'training_steps':0,'pilot':stage!='final','stage':stage,'gate':gate})
    atomic_json(output/'resolved_config.json',resolved);atomic_json(output/'resource_estimate.json',resource_counts(resolved))
    atomic_json(output/'preregistered_contrasts.json',resolved['analysis'])
    atomic_json(output/'status.json',{'state':'prepared','stage':stage,'utc':now()})
    return output


def worker(root,slot,workers):
    from cora.server.runner import assert_sources
    from .execution import execute_item
    root=Path(root);assert_sources(root);c=read_json(root/'resolved_config.json')
    with lock(root/f'worker_{slot}.lock'):
        for position,(i,seed) in enumerate(work_items(c)):
            if position%workers!=slot:continue
            append_json(root/'progress.jsonl',{'utc':now(),'profile':i,'seed':seed,'state':'started'})
            execute_item(root,c,c['profiles'][i],seed)
            append_json(root/'progress.jsonl',{'utc':now(),'profile':i,'seed':seed,'state':'completed'})


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('command',choices=('prepare','run','worker','analyze','export','preview'))
    p.add_argument('--config',default=str(ROOT/'configs/augmentation_v1.json'));p.add_argument('--output',required=True)
    p.add_argument('--stage',choices=('development','pilot','final'),default='pilot');p.add_argument('--review')
    p.add_argument('--workers',type=int,default=4);p.add_argument('--cores',type=int,default=8);p.add_argument('--wall-seconds',type=int,default=3600)
    p.add_argument('--slot',type=int);p.add_argument('--ledger');p.add_argument('--resume',action='store_true');p.add_argument('--render',action='store_true')
    a=p.parse_args()
    from cora.server.runner import configure
    configure('cpu')
    if a.command=='preview':
        config=read_json(a.config);validate_config(config);atomic_json(a.output,{'counts':resource_counts(config),'source_protocol_fingerprint':identity({'sources':sources_identity(),'protocol':config}),
            'final_gate':'external novelty review, matching measured pilot, shared allocation ledger and current storage quota required'});return
    if a.command in ('prepare','run'):
        root=prepare(a.output,read_json(a.config),a.stage,a.review)
        if a.command=='run':
            if (root/'sessions').exists() and not a.resume:raise ValueError('Pass --resume to reuse compatible checkpoints')
            from cora.constrained.runner import run
            run(root,a.workers,a.cores,a.wall_seconds,a.ledger,worker_module='cora.reconfiguration.campaign')
        print(root)
    elif a.command=='worker':
        if a.slot is None or not 0<=a.slot<a.workers:raise ValueError('Valid worker slot required')
        worker(a.output,a.slot,a.workers)
    elif a.command=='export':print(export_bundle(a.output))
    else:
        from .analysis import analyze
        print(analyze(a.output,a.render))

if __name__=='__main__':main()
