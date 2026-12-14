"""Build a local, derived replay capsule for the 200-scene JaxNav cohort.

This checks selected records against their local manifests; it does not attest
their historical provenance, certify anonymity, or reproduce other studies.
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
from pathlib import Path
import re
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
CAMPAIGN = ROOT / 'outputs/external-baseline-jaxnav-v2-20261205/retrieved'
SEAL = ROOT / 'configs/external_baseline_jaxnav_v2_seal.json'
CAPSULE = ROOT / 'experiments/jaxnav_reviewer_replay_draft_20261212_v2/jaxnav-single-unit-draft.zip'
CAPSULE_SHA = '53575fbfe59a6e94eec61cfc2ca0ffd516d48f4c1085d55324bb44e19a9cdd77'
SEAL_SHA = '454a43dd1093aaeab3ab180fa24074cd4f98902546b9c2a75ce0ab5f33195cd4'
PROTOCOL_SHA = '85e2979bc96c7d18bf621d6f3b213a70ac0acb4ae3876d137ab414aa79c6a37e'
TOKEN = re.compile(rb'\b712228[2-9]\b|\b712229[01]\b|/home/[a-z][a-z0-9._-]+/|'
                   rb'jsoule|20[0-9]{2}-[0-9]{2}-[0-9]{2}T[0-9]{2}:[0-9]{2}', re.I)

README = '''# Local derived JaxNav cohort replay draft

This archive includes selected reference records for 200 previously recorded
JaxNav scene seeds, each in isolated and shared contexts. It includes a derived
snapshot of the execution source and a derived seal. The complete original
unit manifests, traces, and historical source archive are not included. It
cannot verify provenance, freeze dates, the physical assumptions or the full
study. Scene seeds and numerical values can be linked to other records, and
the material requires human review of anonymity and third-party rights.

The original snapshot was adapted to remove selected personal paths, an optional
personal-account dependency and creation timestamps; its derived seal was
updated. Relative experiment paths, dates embedded in names, source hashes and
seeds remain and can support linkage to other records. JaxMARL's Apache 2.0
license is included. The other included source and dependencies require separate license
review. The checked local environment used Python 3.12.3, NumPy 2.2.6, SciPy
1.18.1 and JAX/JAXlib 0.4.38. Exact binaries and a clean installation are not
verified. This is an unpublished local draft, not an anonymous release.

From the extracted root, choose a seed from `seeds.json`, an absolute path to
a compatible Python, and a new output directory. Running a scene takes time;
do not infer the full cohort has been replayed from the included checks.

    sha256sum -c SHA256SUMS
    export PYTHON=/absolute/path/to/python
    export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 JAX_PLATFORM_NAME=cpu PYTHONDONTWRITEBYTECODE=1
    export SEED=1133972397
    mkdir -p work
    (cd snapshot && PYTHONPATH=src:third_party/JaxMARL "$PYTHON" scripts/run_decision_probe_campaign.py --seal configs/external_baseline_jaxnav_v2_seal.json --stage assessment --domain jaxnav --seed "$SEED" --output ../work/unit-"$SEED")
    "$PYTHON" compare_replay.py --seed "$SEED" --replay work/unit-"$SEED"
    PYTHONPATH=snapshot/src "$PYTHON" compare_selectors.py --snapshot snapshot --seal snapshot/configs/external_baseline_jaxnav_v2_seal.json --original reference/"$SEED" --replay work/unit-"$SEED" --output work/selectors-"$SEED".json

The first comparison checks physical probe arrays, reference values and fixed
selections within 1e-6 absolute tolerance, with identities and choices exact.
The second recomputes selector and query comparisons from the recorded and
replayed values, but does not check historical external-baseline decisions.
Checksums establish only consistency of the supplied bytes. The local builder
checked selected archived files against their local original manifests; neither
those manifests nor an independent attestation are supplied here.
'''

COMPARE = '''#!/usr/bin/env python3
"""Compare a replay with the corresponding reduced, derived reference."""
import argparse
import json
from pathlib import Path
import compare_impl as compare

p=argparse.ArgumentParser(description=__doc__)
p.add_argument('--seed', type=int, required=True)
p.add_argument('--replay', type=Path, required=True)
a=p.parse_args()
root=Path(__file__).resolve().parent
if a.seed not in json.loads((root/'seeds.json').read_text()):
    raise SystemExit('Seed is not in this cohort')
reference=root/'reference'/str(a.seed)
status=json.loads((a.replay/'status.json').read_text())
if status.get('status')!='complete' or status.get('source_integrity_after_execution')!='verified' or status.get('domain')!='jaxnav' or status.get('seed')!=a.seed:
    raise SystemExit('Replay status is invalid')
banks=compare.npz_compare(reference/'physical_probes.npz',a.replay/'physical_probes.npz')
old=json.loads((reference/'results.json').read_text())
new=json.loads((a.replay/'results.json').read_text())
selection=compare.selection_compare(old,new)
refs={}
for context in ('isolated','shared'):
    path=Path(f'jaxnav_raw/{context}_2/seed_{a.seed}/values.json')
    x=json.loads((reference/path).read_text());y=json.loads((a.replay/path).read_text())
    refs[context]=compare.compare_array(x['values'],y['values'])
passed=banks['within_tolerance'] and selection['within_tolerance'] and all(x['within_tolerance'] for x in refs.values())
print(json.dumps({'within_tolerance':passed,'bank_all_exact':banks['all_exact'],
                  'selections':selection,'references':refs,
                  'scope':'Derived reference and modified snapshot; no original provenance verification'},indent=2))
if not passed:raise SystemExit(1)
'''


def sha(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def check_member(name: str, data: bytes) -> None:
    # Inspect every outer member, including the generated checksum manifest.
    # The numerical NPZ banks are also opened so compressed string/object
    # payloads cannot bypass the check. This is not a full anonymity audit.
    if TOKEN.search(name.encode()) or TOKEN.search(data):
        raise ValueError(f'Known identifying token in {name}')
    if name.endswith('.npz'):
        with np.load(io.BytesIO(data), allow_pickle=False) as archive:
            if not archive.files:
                raise ValueError(f'Empty numerical bank: {name}')
            for key in archive.files:
                if TOKEN.search(key.encode()) or archive[key].dtype.kind not in 'biuf':
                    raise ValueError(f'Unexpected numerical bank member: {name}/{key}')


def archive_members(capsule: Path = CAPSULE) -> dict[str, bytes]:
    raw = capsule.read_bytes()
    if sha(raw) != CAPSULE_SHA:
        raise ValueError('Replay capsule fingerprint mismatch')
    with ZipFile(capsule) as source:
        names = source.namelist()
        if len(set(names)) != len(names):
            raise ValueError('Duplicate source member')
        members = {n: source.read(n) for n in names
                   if n not in ('README.md', 'SHA256SUMS', 'compare_replay.py')
                   and not n.startswith('reference/')}
    if not {'LICENSE-JaxMARL', 'compare_impl.py', 'compare_selectors.py'} <= members.keys():
        raise ValueError('Source capsule incomplete')
    return members


def reference_members(campaign: Path = CAMPAIGN, seal_path: Path = SEAL) -> tuple[list[int], dict[str, bytes]]:
    raw = seal_path.read_bytes()
    if sha(raw) != SEAL_SHA:
        raise ValueError('Original seal fingerprint mismatch')
    seeds = json.loads(raw)['assessment_seeds']
    if len(seeds) != 200 or len(set(seeds)) != 200 or any(type(x) is not int or x < 0 for x in seeds):
        raise ValueError('Invalid cohort seed list')
    units = list(campaign.glob('*/units/jaxnav-*'))
    by_seed = {}
    for path in units:
        if not path.is_dir() or path.is_symlink():
            raise ValueError('Unsafe unit path')
        seed = int(path.name.removeprefix('jaxnav-'))
        if seed in by_seed:
            raise ValueError('Duplicate seed')
        by_seed[seed] = path
    if set(by_seed) != set(seeds):
        raise ValueError('Unit cohort differs from seal')
    result = {}
    for seed in seeds:
        unit = by_seed[seed]
        status = json.loads((unit/'status.json').read_bytes())
        if (status.get('status') != 'complete' or status.get('seed') != seed
                or status.get('domain') != 'jaxnav' or status.get('stage') != 'assessment'
                or status.get('source_integrity_after_execution') != 'verified'
                or status.get('seal_sha256') != SEAL_SHA or status.get('protocol_sha256') != PROTOCOL_SHA):
            raise ValueError(f'Invalid historical unit status: {seed}')
        manifest = json.loads((unit/'manifest.json').read_bytes())['files']
        names = ['results.json', 'physical_probes.npz'] + [
            f'jaxnav_raw/{context}_2/seed_{seed}/values.json' for context in ('isolated','shared')]
        for name in names:
            path = unit/name
            if path.is_symlink() or not path.is_file():
                raise ValueError('Missing or unsafe source reference')
            contents = path.read_bytes()
            if sha(contents) != manifest.get(name):
                raise ValueError(f'Historical manifest mismatch: {seed}/{name}')
            check_member(name, contents)
            result[f'reference/{seed}/{name}'] = contents
    return seeds, result


def build(output: Path) -> None:
    dest = output.resolve()
    if not dest.is_relative_to(ROOT/'experiments') or dest.exists():
        raise ValueError('Output must be a new path below experiments/')
    members = archive_members()
    seeds, references = reference_members()
    members.update(references)
    members['README.md'] = README.encode()
    members['compare_replay.py'] = COMPARE.encode()
    members['seeds.json'] = (json.dumps(seeds, indent=2)+'\n').encode()
    sums = ''.join(f'{sha(data)}  {name}\n' for name,data in sorted(members.items()))
    members['SHA256SUMS'] = sums.encode()
    for name, contents in members.items():
        check_member(name, contents)
    dest.parent.mkdir(parents=True, exist_ok=True)
    with dest.open('xb') as fileobj:
        with ZipFile(fileobj, 'w', compression=ZIP_DEFLATED, compresslevel=6) as out:
            for name,data in sorted(members.items()):
                info = ZipInfo(name, (1980,1,1,0,0,0))
                info.compress_type = ZIP_DEFLATED
                info.external_attr = 0o100644 << 16
                out.writestr(info, data, compress_type=ZIP_DEFLATED, compresslevel=6)
    print(json.dumps({'seeds':len(seeds),'members':len(members),'bytes':dest.stat().st_size,
                      'sha256':sha(dest.read_bytes()),'scope':'partial derived cohort; not an anonymity or provenance proof'}))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    build(parser.parse_args().output)
