import re, sys
from collections import defaultdict

SHAPE_LABEL = {
    ('q8_0','3072','3072'): 'GDP attn_q',
    ('q8_0','3072','9216'): 'GDP attn_k',
    ('q8_0','3072','4608'): 'GDP attn_v',
    ('q8_0','3072','1536'): 'GDP attn_gate',
    ('q8_0','1536','3072'): 'GDP attn_output',
    ('q8_0','3072','24'):   'GDP ssm_alpha',
    ('q8_0','3072','72'):   'GDP ssm_beta',
    ('q8_0','3072','4096'): 'MQA attn_q + shared-expert ffn_up',
    ('q8_0','4096','3072'): 'MQA attn_output + shared-expert ffn_down',
    ('q8_0','3072','256'):  'MQA attn_k/v',
    ('q8_0','3072','12288'):'dense ffn_up',
    ('q8_0','12288','3072'):'dense ffn_down',
    ('q8_0','3072','262144'):'output',
    ('f32','3072','512'):   'indexer_attn_q_b + router ffn_gate_inp',
    ('f32','3072','128'):   'indexer_attn_k',
    ('f32','3072','4'):     'indexer_proj',
    ('f32','3072','768'):   'ffn_latent_down',
    ('f32','768','3072'):   'ffn_latent_up',
    ('f32','3','3'):        'HC mix',
    ('f32','3','1'):        'HC read/write',
    ('mxfp4','768','4096'): 'MXFP4 expert up',
    ('mxfp4','4096','768'): 'MXFP4 expert down',
}

def parse(path):
    rows = {}
    grand = None; graphs = None
    for line in open(path):
        if not line.startswith('GGML_CUDA_PROFILE'): continue
        if 'grand_total_ms=' in line:
            grand = float(re.search(r'grand_total_ms=([\d.]+)', line).group(1))
            graphs = int(re.search(r'graphs_seen=(\d+)', line).group(1))
            continue
        m = re.match(r'GGML_CUDA_PROFILE\s+([\d.]+)\s+([\d.]+)\s+calls=(\d+)\s+avg=([\d.]+)\s+(.*)', line)
        if not m: continue
        ms, pct, calls, avg, key = float(m.group(1)), float(m.group(2)), int(m.group(3)), float(m.group(4)), m.group(5).strip()
        rows[key] = (ms, calls, avg)
    return grand, graphs, rows

def rekey(key):
    # MUL_MAT|name|type|src0=K,N,E|dst=N,T  -> label by shape
    m = re.match(r'(MUL_MAT(?:_ID)?)\|[^|]*\|(\w+)\|src0=(\d+),(\d+),(\d+)\|dst=(\d+),(\d+)', key)
    if m:
        op, typ, k, n, e, dn, dt = m.groups()
        if op == 'MUL_MAT_ID':
            lab = SHAPE_LABEL.get((typ.lower(), k, n), f'MXFP4 {k}x{n}')
            return f'{op}|{lab}|{typ}|{k}x{n}x{e}'
        lab = SHAPE_LABEL.get((typ.lower(), k, n), f'{typ} {k}x{n}')
        return f'{op}|{lab}|{typ}|{k}x{n}|T={dt}'
    # non-matmul: collapse node_N names into op only, keep named ones
    m = re.match(r'(\w+)\|node_\d+.*', key)
    if m: return f'{m.group(1)}|node_*'
    return key

def analyze(path, ngraphs):
    grand, graphs, rows = parse(path)
    agg = defaultdict(lambda: [0.0, 0])
    for k, (ms, calls, avg) in rows.items():
        a = agg[rekey(k)]; a[0] += ms; a[1] += calls
    print(f'=== {path}  grand={grand:.1f} ms over {ngraphs} profiled graphs ({grand/ngraphs:.1f} ms/graph) ===')
    for k, (ms, calls) in sorted(agg.items(), key=lambda kv: -kv[1][0])[:28]:
        print(f'  {ms/ngraphs:8.2f} ms/graph {100*ms/grand:5.2f}% calls={calls:4d}  {k}')
    # category rollups
    cat = defaultdict(float)
    for k, (ms, calls) in agg.items():
        if 'q8_0' in k and 'MUL_MAT|' in k: cat['dense Q8_0 MUL_MAT'] += ms
        elif 'mxfp4' in k.lower(): cat['MXFP4 MUL_MAT_ID'] += ms
        elif 'f32' in k.lower() and 'MUL_MAT' in k: cat['F32 MUL_MAT (indexer/latent/router/HC)'] += ms
        elif k.startswith('GATED_DELTA_NET'): cat['GDP recurrence'] += ms
        elif k.startswith('FLASH_ATTN'): cat['flash attention'] += ms
        elif k.startswith(('SSM_CONV','CONCAT','PAD','REPEAT')): cat['GDP conv/prologue glue'] += ms
        elif 'LIGHTNING_INDEXER' in k or 'TOP_K' in k: cat['indexer'] += ms
        else: cat['other (norms/elementwise/copies)'] += ms
    print('  -- categories (per graph) --')
    for k, ms in sorted(cat.items(), key=lambda kv: -kv[1]):
        print(f'    {ms/ngraphs:8.2f} ms/graph {100*ms/grand:5.2f}%  {k}')
    print()

for p, n in [
    ('build-hip/profile-pp2048-ub2048.txt', 2),
    ('build-hip/profile-pp4096-ub4096.txt', 2),
    ('build-hip/profile-pp512-ub512.txt', 2),
    ('build-hip/profile-pp512-d30000.txt', 2),
]:
    analyze(p, n)
