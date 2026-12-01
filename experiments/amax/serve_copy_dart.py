"""Run the published DART service with the A6000 shared-buffer copy patch."""
from functools import partial
import hashlib
import json
import os
from pathlib import Path
import sys

CHECKS = Path(__file__).resolve().parents[2] / 'checks'
ROOT = CHECKS.parent
sys.path.insert(0, str(CHECKS))

from shared_copy import install

# The model worker imports this entry point again when it is spawned.
install()


def verify_published_c75(path, *, original_check):
    """Use the upstream delivery audit for the prerequisite 150-case C75 run."""
    import navigation_dart50_support as support

    if path is not None:
        return original_check(path)

    def read(relative):
        return json.loads((ROOT / relative).read_bytes())

    comparison = ROOT / 'reports/navigation_dart75_vs50_same150_20261109.json'
    delivery = read('reports/navigation_dart75_vs50_delivery_audit_20261109.json')
    contents = comparison.read_bytes()
    tables = json.loads(contents)
    if hashlib.sha256(contents).hexdigest() != delivery['comparison_sha256']:
        raise ValueError('Published C75 comparison hash differs from its delivery audit')
    evidence = delivery['recounts']['FP16_DART75']
    audit_fields = ('all_three_runtime_audits_passed', 'saved_step_hashes_match', 'original_trajectory_ids_match')
    if (delivery['status'] != 'passed' or tables['status'] != 'complete'
            or evidence['unique_episodes'] != 150 or not all(evidence[k] for k in audit_fields)):
        raise ValueError('C75 delivery audit does not confirm 150 completed, verified episodes')
    previous = read('reports/navigation_abcd_same150_20261109.json')
    raw = 'logs/navigation_dart150_keep75_resumed_20261108T135623640378Z_99f2e6a6/report.json'
    expected_report_hash = 'a4cc1893d9d6a6a8d6764a0cb5621a3c9b78b2e2817bc4370532d41d844efb19'
    if (tables['sources'][raw] != expected_report_hash or previous['sources'][raw] != expected_report_hash
            or previous['c_recovery']['model'] != support.C75_MODEL):
        raise ValueError('C75 model or source report differs from the archived run')
    ids = [str(eid) for i in (1, 2, 3)
           for eid in read(f'datasets/navigation_20261110/batches/batch_{i:02d}.json')['episodes']]
    if len(ids) != 150 or len(set(ids)) != 150 or ids != [str(row['episode_id']) for row in tables['episodes']]:
        raise ValueError('C75 routes differ from the original 150-episode list')
    return {'path': comparison.relative_to(ROOT).as_posix(), 'sha256': delivery['comparison_sha256']}


if __name__ == '__main__':
    group = os.environ.get('VLN_COPY_GROUP')
    if group == 'dart50':
        import navigation_dart50_support as support
        from serve_navigation_dart50 import main
        support.require_c75_complete = partial(verify_published_c75, original_check=support.require_c75_complete)
    elif group == 'dart75':
        from serve_navigation_dart_learning import main
    else:
        raise SystemExit('Set VLN_COPY_GROUP to dart50 or dart75')
    main()
