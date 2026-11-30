"""Readable status, recovery commands and conservative live timing estimates."""
import json,time
from pathlib import Path
root=Path(__file__).resolve().parent/'study'
try:
    plan=json.loads((root/'study_plan.json').read_text())
    status=json.loads((root/'status.json').read_text())
    print('STUDY:',status['state'])
    for config in plan['runs']:
        cfg=json.loads(Path(config).read_text());run=Path(cfg['run_dir'])
        try:s=json.loads((run/'status.json').read_text())
        except (OSError,ValueError):s=dict(state='pending',step=0)
        print(f'{cfg["name"]}: {s["state"]}; step {s["step"]:,}/{cfg["steps"]:,}; '
              f'{s["step"]*32768:,} tokens; last val={s.get("last_val_loss")}')
    print('Checkpoints: each run keeps newest + previous valid full state and best validated weights.')
    print('Pause: create study/STOP. Resume: remove that file and run START_STUDY.ps1.')
except (OSError,ValueError) as exc:print('Status not yet available:',exc)
