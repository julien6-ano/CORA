"""Atomic shared allocation ledger. Unknown outcomes keep their reservation."""
from pathlib import Path
from cora.server.storage import atomic_json,read_json,lock,now

CAPS={'development':64.,'pilot':64.,'final':384.}


def reserve(path,identifier,stage,cores,seconds,metadata=None):
    path=Path(path)
    if stage not in CAPS or type(cores) is not int or cores<1 or seconds<=0:raise ValueError('Invalid allocation')
    with lock(path.with_suffix('.lock')):
        data=read_json(path) if path.exists() else {'version':1,'caps':CAPS,'total_cap':512.,'allocations':{}}
        if data['caps']!=CAPS or data['total_cap']!=512.:raise ValueError('Budget ledger caps changed')
        allocations=data['allocations'];hours=cores*seconds/3600
        if identifier in allocations:
            old=allocations[identifier]
            if (old['stage'],old['cores'],old['reserved_core_hours'])!=(stage,cores,hours):raise ValueError('Conflicting allocation identity')
            return old
        used=lambda entries:sum(a.get('actual_core_hours',a['reserved_core_hours']) for a in entries)
        if used(allocations.values())+hours>512.+1e-10 or used(a for a in allocations.values() if a['stage']==stage)+hours>CAPS[stage]+1e-10:
            raise ValueError('Core-hour ceiling reached; retain partial coverage, do not remove cases')
        allocations[identifier]={'stage':stage,'cores':cores,'reserved_core_hours':hours,'created_utc':now(),
                                 'state':'reserved','metadata':metadata or {}}
        atomic_json(path,data);return allocations[identifier]


def finish(path,identifier,elapsed_seconds):
    path=Path(path)
    with lock(path.with_suffix('.lock')):
        data=read_json(path);entry=data['allocations'][identifier]
        actual=entry['cores']*elapsed_seconds/3600
        if elapsed_seconds<0:raise ValueError('Negative observed allocation')
        if entry['state']=='completed' and abs(entry['actual_core_hours']-actual)>1e-9:raise ValueError('Conflicting finished allocation')
        entry.update(state='completed',actual_core_hours=actual,finished_utc=now(),
                     scheduler_overrun_core_hours=max(0.,actual-entry['reserved_core_hours']))
        # Scheduler overruns are facts to preserve, never clamped away. Every
        # later reservation accounts for them, including any cap breach.
        atomic_json(path,data)
        return entry


def carryover(path,identifier,allocations):
    """Import legacy OAR allocations absent from the shared ledger.

    Unknown scheduler outcomes retain the full requested allocation. Existing
    records are never overwritten or counted again. This is accounting, not a
    new OAR reservation. Called before an augmentation allocation can reserve.
    """
    path=Path(path)
    with lock(path.with_suffix('.lock')):
        data=read_json(path) if path.exists() else {'version':1,'caps':CAPS,'total_cap':512.,'allocations':{}}
        if data['caps']!=CAPS or data['total_cap']!=512.:raise ValueError('Historical ledger caps changed')
        for name,entry in allocations.items():
            if name in data['allocations']:continue
            if entry['stage'] not in CAPS or type(entry['cores']) is not int or entry['cores']<1 or entry['reserved_core_hours']<0:
                raise ValueError('Invalid legacy allocation evidence')
            if 'actual_core_hours' in entry and entry['actual_core_hours']<0:raise ValueError('Negative historical usage')
            data['allocations'][name]={**entry,'created_utc':now(),'accounting_role':'legacy_OAR_carryover','import_receipt':identifier}
        atomic_json(path,data)
        return {'legacy_entries_known':len(allocations),'total_accounted_core_hours':sum(e.get('actual_core_hours',e['reserved_core_hours']) for e in data['allocations'].values())}
