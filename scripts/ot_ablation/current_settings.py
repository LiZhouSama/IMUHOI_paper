"""The current seven-row ablation matrix, shared by all five datasets."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'outputs/IMUHOI++/RNN_cano/ot_ablation_20261102'
DATASETS = ('omomo', 'behave', 'imhd', 'pahoi', 'hodome')
TRAIN_ROWS = {
    'full': 'v2_armrot_biclose',
    'no_closedloop': 'v2abl_no_closedloop_biclose',
    'learned_gate': 'v2abl_learned_gate64_nobiclose',
    'gtc': 'v2_armrot_biclose_gtc',
    'imuhoi3b': 'vc_imuhoi_ot_3branch',
    'imuhoi3b_gtc': 'vc_imuhoi_ot_3branch_gtc',
    'our_vc_imuhoi3b_ot': 'vc_v5_ot_3branch',
}
TABLE_ROWS = ('full', 'no_closedloop', 'learned_gate', 'our_vc_imuhoi3b_ot', 'imuhoi3b')
GTC_ROWS = ('gtc', 'imuhoi3b_gtc')
MARKERS = dict(full=0, no_closedloop=33, learned_gate=86, gtc=8,
               imuhoi3b=0, imuhoi3b_gtc=8, our_vc_imuhoi3b_ot=0)
REGISTRY = OUT / 'current_matrix_revision.json'
