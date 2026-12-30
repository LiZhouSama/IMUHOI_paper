import json, shutil
from pathlib import Path
S=Path('/mnt/d/a_WORK/Projects/PhD/tasks/IMUHOI/demo/captures/visual_gt_poses/vlmphys_source'); V=S/'vlm'
for m in ('gpt','claude'):
    for d in sorted((S/('label_gpt2' if m=='gpt' else 'label_claude')).iterdir()):
        if (d/'labels.json').is_file(): shutil.copy(d/'labels.json',V/'labels'/f'{m}__{d.name}__b1.json')
