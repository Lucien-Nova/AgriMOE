"""Render sealed Train-only alignment results without new model inference."""
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent

def main():
    read = lambda name: json.loads((HERE / name).read_text())
    result, audit = read('result.json'), read('completion_audit.json')
    assert audit['status'] == 'AUDIT_PASS'
    assert hashlib.sha256((HERE / 'result.json').read_bytes()).hexdigest() == audit['result_sha256']
    gate = result['diagnostic_gate']
    lines = ['# AgriMoE 连接器物种词对齐：实测结果（2026-10-16）', '',
        '**范围：64 Train、16 Train来源probe；非独立确认，不是正式Test或SOTA结果。**', '',
        f"- 实验完成，CPU审计：{audit['status']}。",
        f"- 诊断门槛通过：`{str(gate['passed']).lower()}`；`promote=false`。",
        '- 仅现有bridge角色更新，语言端/LoRA/MoE冻结；只优化物种词causal CE，非物种词及EOS无训练损失。',
        '- 固定64更新、512次Train曝光（8遍），microbatch2、accum4、有效batch8、AdamW LR1e-4、WD.01、clip1，BF16。',
        '- eval模式保留梯度，capacity2；未运行Dev/Test、未做风格SFT。', '',
        '| 条件 | 更新前物种词排序 | 更新后物种词排序 | 更新前EM | 更新后EM | 更新前F1 | 更新后F1 |',
        '|---|---:|---:|---:|---:|---:|---:|']
    for key, title in [('train_correct','Train正确图'),('probe_correct','Probe正确图'),
                       ('probe_zero_visual','Probe零视觉'),('probe_wrong_visual','Probe错图')]:
        a,b=result['before'][key],result['after'][key]
        values=[f"{a['crop_accuracy']:.4f}",f"{b['crop_accuracy']:.4f}"]
        for metric in ('free_em','free_f1'):
            values += [f'{v[metric]:.4f}' if metric in v else '未生成' for v in (a,b)]
        lines.append('| '+title+' | '+' | '.join(values)+' |')
    lines += ['', '## 分来源的物种词排序', '', '| 条件/来源 | 更新前 | 更新后 |', '|---|---:|---:|']
    for key in ('train_correct','probe_correct','probe_zero_visual','probe_wrong_visual'):
        for source in result['before'][key]['per_source']:
            a=result['before'][key]['per_source'][source]['crop_accuracy']
            b=result['after'][key]['per_source'][source]['crop_accuracy']
            lines.append(f'| {key}/{source} | {a:.4f} | {b:.4f} |')
    lines += ['', '## 预注册门槛', '']
    for k,v in gate['checks'].items():
        lines.append(f"- `{k}`: {'PASS' if v else 'FAIL'}")
    lines += ['', '## 解释与后续', '',
        '本实验检验固定预算、固定父参数库、仅连接器物种词CE这一具体干预。',
        '门槛失败不证明视觉连接器无法对齐，也不定位唯一根因；不能事后追加步数、换最佳checkpoint或隐去来源退化。',
        ('通过只意味着允许另行注册视觉利用验证，不等于可以晋级或宣称泛化。' if gate['passed'] else
         '按注册停止该配方，不扩大训练，不启动风格SFT，不替换正式模型。'),
        '正确/零/错图比较只支持本小批Train来源诊断；零视觉为零输入特征，不等同移除整个视觉前缀。',
        '', '## 审计与文件', '',
        '- `candidate_scores.json` / `generations.json`：训练前后原始测量。',
        '- `first_backward_audit.json`：梯度是否从语言端传回视觉前缀。',
        '- `frozen_audit.json` / `completion_audit.json`：冻结参数、预算与CPU复核。',
        '- `alignment_seal.json`：先封存原始测量及checkpoint，再汇总指标。',
        '- 本轮没有Stage1数值重编码回放，不把源追溯通过当作该检查已完成。',
        '- 正式三seed Test、旧权重及Native400保持不变，Native references未读取。', '']
    with (HERE / 'METRICS.md').open('x') as stream:
        stream.write('\n'.join(lines))
    files=[p for p in sorted(HERE.iterdir()) if p.is_file() and p.name!='paper_evidence_manifest.json' and not p.name.endswith('.tmp')]
    manifest={'status':'SEALED','promote':False,'sft_started':False,'independent_confirmation':False,
              'artifacts':[{'path':str(p.relative_to(HERE.parents[1])),
                            'sha256':hashlib.sha256(p.read_bytes()).hexdigest(),'bytes':p.stat().st_size} for p in files]}
    with (HERE / 'paper_evidence_manifest.json').open('x') as stream:
        json.dump(manifest,stream,indent=2)
    print('\n'.join(lines[:22]))

if __name__=='__main__':
    main()
