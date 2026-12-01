"""Run the A6000 visual token pruning port with LMDeploy's in-process engine."""
import argparse
from dataclasses import asdict
from importlib.metadata import version
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
CHECKS = ROOT / 'checks'
GROUPS = ('dart75', 'dart50', 'fastv75', 'fastv50', 'sparsevlm75', 'sparsevlm50')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--group', required=True, choices=GROUPS)
    parser.add_argument('--run-dir', required=True, type=Path, help='New service directory under logs/')
    parser.add_argument('--port', required=True, type=int)
    args = parser.parse_args()
    target = args.run_dir.resolve()
    if not target.is_relative_to(ROOT / 'logs') or target == ROOT / 'logs':
        parser.error('--run-dir must be under logs/')

    sys.path.insert(0, str(CHECKS))
    from navigation_stage2_common import GROUPS as stage2, digest, write
    from navigation_latency_inprocess_20261120 import install
    from lmdeploy import PytorchEngineConfig
    from lmdeploy.messages import VisionConfig
    from lmdeploy.pytorch.models.patch import update_custom_module_map

    versions = {k: version(k) for k in ('lmdeploy', 'torch', 'transformers', 'triton')}
    if versions != dict(lmdeploy='0.11.1', torch='2.5.1+cu121', transformers='4.57.6', triton='3.1.0'):
        raise ValueError(f'Unexpected inference runtime: {versions}')
    group = args.group
    method, ratio = group[:-2], int(group[-2:]) / 100
    mapping = CHECKS / {'dart50': 'navigation_dart50_module_map.py',
                        'dart75': 'navigation_dart_module_map.py'}.get(group, 'navigation_stage2_module_map.py')
    weights = ROOT / stage2['fp16']['model']
    weight_hash = digest(weights / 'model.safetensors')
    target.mkdir(parents=True, exist_ok=False)
    os.environ.update(
        PROJECT2_STAGE2_METHOD=method, PROJECT2_STAGE2_KEEP_RATIO=str(ratio),
        PROJECT2_STAGE2_PROFILE='navigation', PROJECT2_STAGE2_RUN_DIR=str(target),
        PROJECT2_LATENCY_EXECUTOR='uni', PROJECT2_LATENCY_PREFILL_INTERVAL='2',
        PROJECT2_LATENCY_INPROCESS='1',
    )
    if method == 'dart':
        prefix = 'PROJECT2_DART50_' if group == 'dart50' else 'PROJECT2_DART_'
        for name, value in [('KEEP_RATIO', str(ratio)), ('PROFILE', 'navigation'), ('RUN_DIR', str(target))]:
            os.environ[prefix + name] = value
    os.environ['PYTHONPATH'] = str(CHECKS) + os.pathsep + os.environ.get('PYTHONPATH', '')
    update_custom_module_map(str(mapping))
    install()
    engine = PytorchEngineConfig(
        dtype='float16', tp=1, dp=1, session_len=4096, custom_module_map=str(mapping),
        max_batch_size=1, max_prefill_token_num=3072, cache_max_entry_count=.35,
        num_gpu_blocks=64, eager_mode=True, enable_prefix_caching=False,
        enable_microbatch=False, enable_metrics=False, quant_policy=0, prefill_interval=2,
        distributed_executor_backend='uni', enable_mp_engine=True, mp_engine_backend='mp',
    )
    model_name = 'navigation-repair-' + group
    write(target / 'launch.json', dict(
        group=group, model_name=model_name, keep_ratio=ratio, method=method,
        model_weights_sha256=weight_hash, versions=versions, module_map_sha256=digest(mapping),
        engine=json.loads(json.dumps(asdict(engine), default=lambda v: v.value)),
        eager_reason='Dynamic pruning and KV layout use the original eager decoding adapter.',
    ))
    from lmdeploy.serve.openai.api_server import serve
    serve(str(weights), model_name=model_name, backend='pytorch', backend_config=engine,
          vision_config=VisionConfig(1), server_name='127.0.0.1', server_port=args.port,
          max_concurrent_requests=1, log_level='WARNING', max_log_len=64)


if __name__ == '__main__':
    main()
