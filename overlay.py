#!/usr/bin/env python3
"""Generate a local ring or direct-pair overlay from a working spark-ds41f 1214 site configuration."""
import argparse
import json
import os
import platform
from pathlib import Path

from materialize import require, verify

GLP = {
    'served_model_name': 'deepseek-v4.1-flash-weightless', 'alpha': 0.65,
    'repo': 'Mike7jaz/DeepSeek-V4.1-Flash-1214-abliterated-cyber-GLP-27-L11-37-a0.65',
    'revision': '2d1b99f192bb6952767f24bebb1342a8342276c6',
    'file': 'glp.deepseek-v41-flash-1214-GLP-27-L11-37-a0.65.gguf',
    'sha256': 'd2a32d3f5f397003cea9d89ddafeb48cbc82a4f4b2a6fd0bff6d61ef0d875243',
    'generation_defaults': {'temperature': 0.3, 'top_p': 0.95},
}
IMAGE = 'spark-ds41f:1214-wob1'


def profile(checkout, base, directory, shape='tp4-ring'):
    require(shape in ('tp4-ring', 'tp2-direct'), 'unsupported topology')
    require(directory.is_absolute() and directory != Path('/') and
            not any(c in str(directory) for c in ':,{} \t\n'), 'use a dedicated absolute mount path')
    root = Path(checkout).resolve()
    source = (root / base).resolve()
    rel = str(source.relative_to(root))
    raw = json.loads(source.read_text())
    upstream = 'config/cluster.json'
    link = {'config': rel}
    if rel == upstream:
        link['shape'] = shape
        sets = {}
    else:
        extends = raw.get('extends', {})
        require(extends.get('shape') == shape and extends.get('config') == upstream,
                'use a matching site overlay directly on config/cluster.json')
        sets = raw.get('set', {})
        require(not {'nodes', 'pipeline_parallel_size', 'serve_args'} & sets.keys(),
                'unsupported parallelism or serve_args override')
    recipe = json.loads((root / upstream).read_text())
    require(recipe['container']['image'] == 'spark-ds41f:1214'
            and recipe['model'] == 'v41-flash-1214', 'wrong release')
    require(sets.get('glp', GLP) == GLP, 'conflicting GLP configuration')
    mounts = sets.get('container', {}).get('mounts', recipe['container']['mounts'])
    require(not any(m[1] == '/wob' for m in mounts), 'duplicate /wob mount')
    result = {
        'extends': link,
        'set': {'container': {'image': IMAGE,
                              'mounts': [*mounts, [str(directory), '/wob', 'ro']]},
                'glp': GLP},
        'serve_options': {'--host': '127.0.0.1'},
    }

    if shape == 'tp2-direct':
        require(os.sysconf('SC_PAGE_SIZE') == 4096, 'this experimental profile is for 4 KiB only')
        require(mounts == [['{checkout}/cache', '/cache', 'rw']],
                'the two-node profile needs the default cache mount')
        # Isolate the expert packs and JIT cache from any other serving topology.
        result['set']['container'].update(
            image='spark-ds41f:1214-wob2-test', name='spark-ds41f-trial',
            mounts=[['{checkout}/cache-tp2-1214', '/cache', 'rw'], [str(directory), '/wob', 'ro']])
        result['set'].update(
            host=dict(kernel=dict(release=platform.release(), page_size=4096,
                                  memory_saver_required=False),
                      display_carveout_weights=False, memguard_gib=3, startup_memguard_gib=5),
            expert_offload=dict(global_slots=8300, cache_dir='/cache/ds41_expert_slots'),
            deployment=dict(ready_url='http://127.0.0.1:18000/v1/models'))
        result['serve_options']['--port'] = '18000'
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--base', default='config/cluster.json', help='relative to checkout')
    parser.add_argument('--shape', choices=['tp4-ring', 'tp2-direct'], default='tp4-ring')
    parser.add_argument('--directory', required=True, type=Path)
    parser.add_argument('--out', type=Path, default=Path('config/cluster-wob.local.json'))
    args = parser.parse_args()
    config = profile(Path.cwd(), args.base, args.directory, args.shape)
    verify(args.directory / 'extra.safetensors')
    require(args.out.name.endswith('.local.json'), 'output must be a .local.json profile')
    with args.out.open('x') as f:
        json.dump(config, f, indent=2)
        f.write('\n')
    print('Created', args.out)
