"""Publish only the active matrix; pending jobs never inherit stale metrics."""
import fcntl
import json
from pathlib import Path
import shutil
import sys

import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from scripts.ot_ablation.current_settings import OUT, DATASETS, TRAIN_ROWS, TABLE_ROWS, GTC_ROWS, REGISTRY
from scripts.ot_ablation.summarize_ot_ablation import TABLE_METRICS, summarize, table_values

REPORT = ROOT / 'experiments/07_ot_module_ablation'
CONFIG_KEYS = ['object_trans_arch', 'velocity_contact_arch', 'object_trans_per_hand_heads', 'object_trans_three_heads',
               'object_trans_per_hand_biclose', 'object_trans_gate_hidden_dim', 'object_trans_gate_num_layers',
               'object_trans_state_feedback', 'object_trans_bimanual_closure', 'object_trans_forearm_obj_rotation',
               'v2_fk_filter_alpha', 'v2_fk_filter_beta', 'object_trans_v2_fusion', 'object_trans_static_candidate',
               'object_trans_static_gate', 'ot_train_oracle_contact', 'human_pose_smoothing_half_width',
               'online_obj_vel_init_diff_frames', 'epochs', 'joint_train_epochs', 'loss_weights',
               'object_trans_arch_loss_weights']


def publish():
    invariance_path = OUT / 'preflight/postimplementation_evaluation/verification.json'
    invariance = json.loads(invariance_path.read_text())
    if not invariance.get('passed') or len(invariance.get('results', [])) != 10:
        raise RuntimeError('Published-checkpoint metric invariance has not passed')
    registry = json.loads(REGISTRY.read_text())
    results = {ds: summarize(ds, registry=registry) for ds in DATASETS}
    config_receipt = {}
    for name, rows in [('paper', TABLE_ROWS), ('gtc', GTC_ROWS)]:
        lines = ['# ' + ('OT 消融结果' if name == 'paper' else 'GT 接触实验'), '',
                 '五个数据集统一使用2026-11-07确认的新定义。误差单位 cm；抖动沿用发表版。按序列等权平均，各指标越低越好。'
                 '最优值按未舍入数值、在各数据集本表已完成行内选取并加粗；待完成行显示横线。', '',
                 '| 数据集 | 行 | ' + ' | '.join(v[0] for v in TABLE_METRICS.values()) + ' |',
                 '|---|---|' + '---:|' * len(TABLE_METRICS)]
        tex = [r'\begin{tabular}{llrrrrr}', r'\toprule',
               r'Dataset & Row & Obj. & HOI & Bi. obj. & Bi. HOI & Jitter \\', r'\midrule']
        for ds, report in results.items():
            for row in rows:
                label = row if row in report['metrics'] else row + '（待完成）'
                lines.append('| ' + ds.upper() + ' | ' + label + ' | ' + ' | '.join(table_values(report['metrics'], row, displayed_rows=rows)) + ' |')
                tex.append(ds.upper() + ' & ' + row.replace('_', r'\_') + ' & ' + ' & '.join(table_values(report['metrics'], row, True, rows)) + r' \\')
        tex += [r'\bottomrule', r'\end{tabular}']
        if name == 'paper':
            lines += ['', 'GT 接触实验另见 [gtc_table.md](gtc_table.md)。进度见 [progress.md](progress.md)。', '',
                      '<!-- ABLATION_NOTES -->', '', (REPORT / 'ablation_notes.md').read_text().strip()]
        else:
            lines += ['', '`gtc` 为 full（IMUHOI++），`imuhoi3b_gtc` 为原版三分支；训练、验证和测试均替换为 GT 接触，分别与各自预测接触行比较。']
        (REPORT / (name + '_table.md')).write_text('\n'.join(lines) + '\n')
        (REPORT / (name + '_table.tex')).write_text('\n'.join(tex) + '\n')
    for ds, report in results.items():
        target = REPORT / ds
        target.mkdir(exist_ok=True)
        for name in ('metrics.json', 'summary.md', 'paper_table.tex', 'gtc_table.md', 'gtc_table.tex'):
            shutil.copy2(OUT / ds / name, target / name)
        for row in report['metrics']:
            cfg = yaml.safe_load((Path(report['row_outputs'][row]) / TRAIN_ROWS[row] / 'config.yaml').read_text())
            if row == 'learned_gate':
                if not all(cfg.get(k) is True for k in ('object_trans_three_heads', 'object_trans_state_feedback', 'object_trans_forearm_obj_rotation')):
                    raise RuntimeError('learned_gate must retain three heads and closed loop')
                if cfg.get('object_trans_bimanual_closure') or (cfg.get('object_trans_gate_hidden_dim'), cfg.get('object_trans_gate_num_layers')) != (64, 1):
                    raise RuntimeError('learned_gate must disable biclose and use gate 64x1')
            if row == 'no_closedloop' and not cfg.get('object_trans_per_hand_biclose'):
                raise RuntimeError('no_closedloop must retain biclose')
            config_receipt[ds + '/' + row] = {k: cfg.get(k) for k in CONFIG_KEYS}
    (REPORT / 'effective_configs.json').write_text(json.dumps(config_receipt, indent=2, ensure_ascii=False) + '\n')
    shutil.copy2(invariance_path, REPORT / 'published_metric_invariance.json')
    shutil.copy2(REGISTRY, REPORT / 'current_matrix_revision.json')
    completed = sum(len(report['metrics']) for report in results.values())
    readme = ['# OT 模块消融：五数据集统一新设置', '',
              '状态：已完成 %d / 35 个正式结果，其中 OMOMO 7 个复用已验收的新设置结果；另外四个数据集各重训7项。' % completed, '',
              '主表：[paper_table.md](paper_table.md)；GT 接触实验：[gtc_table.md](gtc_table.md)；进度：[progress.md](progress.md)。', '',
              '当前唯一配置映射为 `scripts/ot_ablation/current_settings.py`；执行入口为 `scripts/ot_ablation/run_remaining_current.py`。'
              '完整指标及配对 bootstrap 1000次的95%区间保存在各数据集 summary.md / metrics.json。', '',
              '全部 Python 使用 `/workspace/envs/IMUHOI/bin/python`；seed42，参考路径噪声 key，在线窗口60、前瞻10、HP平滑半宽7、速度差分初始化3帧。'
              '复用各数据集原始阶段HP/VC检查点，从头训练OT及联合阶段；轮数与早停由原编排器自动按训练步数缩放。', '',
              '仅GPU0/1，每卡最多两个本轮任务。资源门按显存、主存和输出盘空间派发。出现异常先等待同卡本轮其他任务结束，'
              '保留失败目录，在新目录确定性单独从头重跑一次；不续训崩溃检查点。单独重跑仍失败则停止该卡队列。', '',
              '输出：`' + str(OUT / 'revisions' / registry['revision']) + '`，位于 /workspace 文件系统。'
              '旧结果、旧说明保留在该目录的 previous_report 和原有 revisions 归档中，当前表格仅显示新定义。', '',
              '前置验收：发表检查点10/10完整在线复现通过（容差0.05cm）；默认前向与初始化逐位一致；噪声key映射检查通过。'
              '本轮测试、配置dry-run、源码与检查点哈希和资源记录均保存在本轮输出目录。', '',
              '单种子；best和早停延续原流程，依据测试窗口损失。A/B是成组机制消融，不能将差值归因于单个组件。', '',
              '详细机制说明见 paper_table.md；该说明由 ablation_notes.md 生成。']
    (REPORT / 'README.md').write_text('\n'.join(readme) + '\n')


def main():
    REPORT.mkdir(parents=True, exist_ok=True)
    with (REPORT / '.publish.lock').open('w') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        publish()


if __name__ == '__main__':
    main()
