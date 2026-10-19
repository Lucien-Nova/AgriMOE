"""Render audited tiny-Train diagnostic results; never load a model."""
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent

def main():
    read = lambda name: json.loads((HERE / name).read_text())
    result, audit = read('result.json'), read('completion_audit.json')
    assert audit['status'] == 'AUDIT_PASS'
    assert hashlib.sha256((HERE / 'result.json').read_bytes()).hexdigest() == audit['result_sha256']
    gates = {arm: result['arms'][arm]['diagnostic_gate']['passed'] for arm in result['arms']}
    lines = ['# AgriMoE 极小样本前缀可学习性诊断（2026-10-16）', '',
        '**范围：4张Train图像，每来源2个不同物种；所有指标均在这4条上，不是泛化或SOTA成绩。**', '',
        '- 每臂32更新、128样本曝光；micro2、accum2、有效batch4。两臂共64更新/256曝光。',
        '- direct_prefix：全模型冻结，只优化每张图的独立前缀，LR.01/WD0。它是受监督的接口诊断，不是图像理解模型。',
        '- connector：仅现有bridge角色更新，语言/LoRA/MoE冻结，LR1e-4/WD.01。',
        '- 两臂只监督物种词，clip1，BF16，eval+grad，capacity2；参数量/优化器配方不匹配，不能当公平模型优劣对照。',
        '- direct的零/错控制作用于前缀；connector的零/错控制作用于输入视觉特征，不把两者混称为同一干预。', '',
        '| 臂/条件 | 更新前物种词8选1 | 更新后 | 更新前EM | 更新后EM | 更新前F1 | 更新后F1 |',
        '|---|---:|---:|---:|---:|---:|---:|']
    for arm, values in result['arms'].items():
        for condition in ('correct', 'zero_visual', 'wrong_visual'):
            before, after = values['before'][condition], values['after'][condition]
            metrics = [f"{d[k]:.4f}" for k in ('crop_accuracy', 'free_em', 'free_f1') for d in (before, after)]
            lines.append('| '+arm+'/'+condition+' | '+' | '.join(metrics)+' |')
    lines += ['', '## 分来源物种词排序', '', '| 臂/来源/条件 | 更新前 | 更新后 |', '|---|---:|---:|']
    for arm, values in result['arms'].items():
        for condition in ('correct', 'zero_visual', 'wrong_visual'):
            for source in values['before'][condition]['per_source']:
                before = values['before'][condition]['per_source'][source]['crop_accuracy']
                after = values['after'][condition]['per_source'][source]['crop_accuracy']
                lines.append(f'| {arm}/{source}/{condition} | {before:.4f} | {after:.4f} |')
    lines += ['', '## 预注册门槛与决策', '']
    for arm, values in result['arms'].items():
        gate = values['diagnostic_gate']
        lines.append(f"- {arm}: {'PASS' if gate['passed'] else 'FAIL'}；" + ', '.join(f'{k}={v}' for k,v in gate['checks'].items()))
    if gates['connector']:
        conclusion = '连接器在4条训练图像上通过可学习性门槛。仅允许另行注册更大均衡Train和图像分组隔离的未更新验证；不自动进入SFT或晋级。'
    elif gates['direct_prefix']:
        conclusion = '直接前缀可学，但连接器未通过。说明该接口在此干预下可被优化驱动；优先定位连接器映射/优化，而不是直接扩大数据。不是唯一根因证明。'
    else:
        conclusion = '直接前缀正控制和连接器均未通过。当前有限配方下可学习性未建立，不扩大数据；先复核输入契约、语言端适配及有限优化预算，不能宣称接口本质不可学。'
    lines += ['', conclusion, '', '## 完整性与限制', '',
        '- 训练/评估退出0，CPU审计AUDIT_PASS；CPU审计复算封存测量，不冒充GPU重放。',
        '- 68项CPU测试通过。原始候选分词损失、生成、训练历史、冻结审计和checkpoint先seal，再汇总。',
        '- 没有旧16probe/Dev/Test前向，没有SFT、数据扩容、正式权重替换或Native references读取。',
        '- Stage1重新编码与缓存的数值一致性仍未验证，本轮不声称已补齐。',
        '- 注册前一次CPU配置生成在新测试尚未完成时停止，随后prepare因配置未生成而退出；当时无注册、模型forward或参数更新，原日志已保留。',
        '- direct_prefix.pt 是按样本ID优化的前缀表，不是从新图像预测前缀的模型；其高分不得作为图像理解提升。', '']
    with (HERE / 'METRICS.md').open('x') as stream:
        stream.write('\n'.join(lines))
    artifacts = [{'path': str(p.relative_to(HERE.parents[1])), 'sha256': hashlib.sha256(p.read_bytes()).hexdigest(),
                  'bytes': p.stat().st_size} for p in sorted(HERE.iterdir()) if p.is_file() and p.name != 'paper_evidence_manifest.json']
    with (HERE / 'paper_evidence_manifest.json').open('x') as stream:
        json.dump({'status':'SEALED','promote':False,'sft_started':False,'artifacts':artifacts},stream,indent=2)
    print('\n'.join(lines[:23]))

if __name__ == '__main__':
    main()
