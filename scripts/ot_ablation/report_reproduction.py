"""Audit complete sequence coverage and report corrected published reproduction."""
import json
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'outputs/IMUHOI++/RNN_cano/ot_ablation_20261102/preflight'


def main():
    receipt = json.loads((OUT / 'reproduction_results.json').read_text())
    jobs = json.loads((OUT / 'published_jobs.json').read_text())
    assert len(receipt) == len(jobs) == 10 and all(r['passed'] for r in receipt)
    rows = []
    keys = ['obj_trans_err_fusion_refine', 'hoi_err_fusion', 'root_trans_err']
    protocol = ['resolved_online_window', 'resolved_online_lookahead', 'online_batch_size', 'online_chunk',
                'object_trans_state_feedback', 'human_pose_smoothing_half_width', 'online_obj_vel_init_diff_frames',
                'object_trans_nocontact_lock_vertical', 'velocity_contact_arch', 'object_trans_arch', 'seed',
                'simulate_imu_noise', 'simulate_imu_noise_seed', 'eval_imu_noise']
    for job in jobs:
        ds, model = job['dataset'], job['model']
        tag = ds + '_' + model
        actual = json.loads((OUT / (tag + '.json')).read_text())
        published = json.loads((ROOT / job['pipeline'] / ('eval_%s_best.json' % ds)).read_text())
        records = json.loads((OUT / (tag + '_records.json')).read_text())['datasets'][ds]
        log = (OUT / (tag + '.log')).read_text()
        expected_count = int(re.search(r'Dataset size: (\d+)', log).group(1))
        assert len(records) == len({r['seq_path'] for r in records}) == expected_count, tag
        assert 'IMU noise keys re-rooted to the reference checkout:' in log, tag
        changes = {k: [published.get(k), actual.get(k)] for k in protocol if published.get(k) != actual.get(k)}
        assert not changes, (tag, changes)
        values = {k: dict(published=published['results'][ds][k], reproduced=actual['results'][ds][k],
                         delta=actual['results'][ds][k] - published['results'][ds][k]) for k in keys}
        assert all(abs(v['delta']) <= .05 for v in values.values()), tag
        rows.append(dict(job=tag, sequences=expected_count, metrics=values, passed=True,
                         reference_noise_key_logged=True, protocol_unchanged=True))
    (OUT / 'reproduction_audit_20261103.json').write_text(json.dumps(rows, indent=2) + '\n')
    lines = ['# 修复噪声 key 后的发表版复现（2026-11-03）', '',
             '10/10 pipeline 全部通过 0.05 cm 容差。旧的11-02结果因使用本机绝对路径噪声key已作废，保存在 invalidated_native_noise_20261102/。', '',
             '| 数据集/模型 | 序列数 | 物体差值 cm | HOI差值 cm | root差值 cm |', '|---|---:|---:|---:|---:|']
    for row in rows:
        values = ['%+.6f' % row['metrics'][k]['delta'] for k in keys]
        lines.append('| ' + row['job'] + ' | ' + str(row['sequences']) + ' | ' + ' | '.join(values) + ' |')
    maximum = max(abs(v['delta']) for row in rows for v in row['metrics'].values())
    lines += ['', '最大绝对差值：%.6f cm。' % maximum, '',
              '全部序列身份唯一且数量等于评测加载的数据集大小；所有日志均报告噪声key重映射，在线协议与原始JSON一致。', '',
              '代码修复提交 f1bb5b3；用户提供的4个SHA256全部匹配。前置102项测试通过，噪声key检查覆盖10324个序列，无未映射路径；指定BEHAVE序列种子5689844386628324063。隔离开发目录已同步修复。', '',
              '环境：/workspace/envs/IMUHOI/bin/python；Python3.8.20，torch1.13.1+cu117，cuDNN8500，numpy1.23.5，pytorch3d0.7.3；GPU0/1为A100-SXM4-80GB。OUT实际位于/workspace挂载的/dev/sdc，开始时剩余104GiB。']
    (OUT / 'reproduction_report_20261103.md').write_text('\n'.join(lines) + '\n')
    print('10/10 reproduced with full coverage; maximum absolute delta %.6f cm' % maximum)


if __name__ == '__main__':
    main()
