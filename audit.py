"""Consistency checks and final SHA-256 provenance manifest."""
import csv, hashlib, json, math
from pathlib import Path

ROOT=Path(__file__).resolve().parent

def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def main():
    count=0;initial={}
    for p in sorted((ROOT/'results').glob('bf16_*.json')):
        if p.stem.startswith('bf16_suite'): continue
        d=json.loads(p.read_text())
        assert d['device']=='NVIDIA GeForce RTX 4070 Laptop GPU'
        assert d['parameters']==124337664 and d['matrix_count']==48
        assert d['training_tokens_processed']==25600
        assert d['probes'] in [0,48*99]
        assert 0<=d['hits']<=d['probes']
        assert d['args']['orth_dtype']=='bfloat16'
        initial.setdefault(d['args']['seed'],set()).add(d['initial_matrix_sha256'])
        rr=list(csv.DictReader(p.with_suffix('.csv').open()))
        assert len(rr)==100
        assert int(rr[-1]['orth_flops'])==d['orth_flops']
        assert int(rr[-1]['hits'])==d['hits']
        assert all(math.isfinite(float(r['loss'])) for r in rr)
        count+=1
    assert count==15 and len(initial)==3 and all(len(s)==1 for s in initial.values())
    for name in ['microbench_raw.csv','microbench_raw_bf16.csv']:
        rows=list(csv.DictReader((ROOT/'results'/name).open()))
        assert len(rows)==4*10*5
        assert all(float(r['wall_ms'])>0 and int(r['calls'])==20 for r in rows)
        assert all(int(r['hits'])==20 for r in rows if r['mode']=='cache_hit')
        assert all(int(r['hits'])==0 for r in rows if r['mode']=='cache_miss')
    assert json.loads((ROOT/'results/validation.json').read_text())['passed']
    assert json.loads((ROOT/'results/precision_diagnostics.json').read_text())['forced_refresh_bf16_bitwise_equal']
    files={str(p.relative_to(ROOT)).replace('\\','/'):dict(bytes=p.stat().st_size,sha256=digest(p))
           for p in sorted(ROOT.rglob('*')) if p.is_file() and '__pycache__' not in str(p)
           and p.name!='manifest.json' and '.git' not in p.parts and 'work' not in p.relative_to(ROOT).parts}
    manifest=dict(date='2026-10-31',primary_training_runs=15,seeds=[17,29,43],
        audit_passed=True,source_urls={
            'paper':'https://arxiv.org/html/2606.16371v1',
            'model.py':'https://raw.githubusercontent.com/karpathy/nanoGPT/master/model.py',
            'data/input.txt':'https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt',
            'gpt2_vocab':'https://openaipublic.blob.core.windows.net/gpt-2/encodings/main/vocab.bpe',
            'gpt2_encoder':'https://openaipublic.blob.core.windows.net/gpt-2/encodings/main/encoder.json'},
        paper_pdf_sha256='c1900f7fd79381324a930aaa8e62d186d16b130f3ba53f58c835286710157e1c',
        supplemental_fp32_training=['pilot_gram','pilot_cache_g5','standard_g2_s17'],
        report_render_qa=dict(pages=7,all_pages_visually_inspected=True),
        reports={p.name:dict(bytes=p.stat().st_size,sha256=digest(p))
                 for p in [ROOT.parent/'cachemuon_midterm_report.pdf',
                           ROOT.parent/'cachemuon_midterm_report.md'] if p.exists()},
        files=files)
    (ROOT/'manifest.json').write_text(json.dumps(manifest,indent=2))
    print('AUDIT PASSED: 15 training runs, 400 microbenchmark trial rows, finite losses, matched initializations and manifest hashes.')

if __name__=='__main__': main()
