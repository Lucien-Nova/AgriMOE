"""Independent bounded-diagnostic completion audit; no model forward or update."""

from __future__ import annotations

import json
import math
import random
from pathlib import Path

import torch

from scripts.verify_agrimoe_diagnostic_assets import ROOT, digest, verify_assets


def require(value, message):
    if not value:
        raise ValueError(message)


def load(path):
    return json.loads((ROOT / path).read_text())


def close(a, b):
    return math.isclose(a, b, rel_tol=1e-10, abs_tol=1e-12)


def gate(initial, final):
    drop = (initial['language_loss'] - final['language_loss']) / initial['language_loss']
    return {'language_loss_relative_drop': drop, 'final_micro_token_f1': final['token_f1'],
            'passed': drop >= .5 and final['token_f1'] >= .8}


def pair_identity(sample):
    return sample.stage2.pair_id or sample.stage2.sample_id


def independently_bootstrap(candidate, control, repeats=2000, seed=20261013):
    candidate_map = {row['sample_id']: row for row in candidate}
    control_map = {row['sample_id']: row for row in control}
    require(len(candidate_map) == len(candidate) and len(control_map) == len(control), 'duplicate score ID')
    require(set(candidate_map) == set(control_map), 'paired score ID mismatch')
    groups = {}
    for row in candidate:
        sid = row['sample_id']
        key = (row['dataset'], row['task_category'])
        require(key == (control_map[sid]['dataset'], control_map[sid]['task_category']), 'paired stratum mismatch')
        groups.setdefault(key, []).append(sid)
    rng = random.Random(seed)
    draws = []
    for _ in range(repeats):
        differences = []
        for ids in groups.values():
            sampled = [rng.choice(ids) for _ in ids]
            differences.append(sum(candidate_map[sid]['token_f1'] - control_map[sid]['token_f1']
                                   for sid in sampled) / len(sampled))
        draws.append(sum(differences) / len(differences))
    draws.sort()
    observed = sum(sum(candidate_map[sid]['token_f1'] - control_map[sid]['token_f1'] for sid in ids)
                   / len(ids) for ids in groups.values()) / len(groups)
    return observed, [draws[int(.025 * repeats)], draws[int(.975 * repeats) - 1]]


def main():
    from agrimoe.evaluation.formal_vlm import score_prediction_rows, paired_stratified_bootstrap
    from agrimoe.trainers.vision_language_trainer import answer_token_f1, normalized_exact_match
    from scripts import evaluate_agrimoe_balanced_expansion_dev as balanced
    from scripts import audit_agrimoe_dense_moe_diagnostic as dense_audit

    output = ROOT / 'outputs/agrimoe_diagnostics_20261012_v1'
    seal = load(output / 'execution_seal.json')
    for name, expected in seal['artifacts'].items():
        require(digest(ROOT / name) == expected, f'prelaunch artifact changed: {name}')
    for name, expected in seal['qwen_sha256'].items():
        require(digest(Path(seal['qwen_model']) / name) == expected, f'base weight changed: {name}')
    protected = verify_assets(ROOT, load(output / 'protected_assets_before.json'))
    (output / 'protected_assets_after.json').write_text(json.dumps(protected, indent=2) + '\n')
    require(load(output / 'pipeline_status.json')['status'] == 'COMPLETE', 'pipeline not complete')
    for phase in ('supervision', 'visual'):
        require((output / f'{phase}_exit_code.txt').read_text().strip() == '0', f'{phase} exit failure')
    supervision_path = ROOT / 'outputs/agrimoe_supervision_diagnostic_20261012_v1'
    evaluation = load(supervision_path / 'evaluation.json')
    completion = load(supervision_path / 'completion.json')
    steps = load(supervision_path / 'steps.json')
    require(len(steps) == 64 and [row['update'] for row in steps] == list(range(1, 65)), 'supervision update budget drift')
    require([row['exposures'] for row in steps] == [8 * i for i in range(1, 65)], 'supervision exposure budget drift')
    require(completion['updates'] == 64 and completion['exposures'] == 512, 'supervision completion budget mismatch')
    require(completion['checkpoint_sha256'] == digest(supervision_path / 'checkpoint_final.pt'), 'final checkpoint changed')
    require(load(supervision_path / 'run_started.json')['fresh_optimizer_state_entries'] == 0, 'optimizer not fresh')
    require(seal['created_unix'] <= (supervision_path / 'run_started.json').stat().st_mtime, 'execution seal late')
    for phase in ('initial', 'final'):
        values = evaluation[phase]
        rows = values['predictions']
        require(len(rows) == 32 and len({row['sample_id'] for row in rows}) == 32, 'supervision prediction identity')
        f1 = sum(answer_token_f1(row['prediction'], row['reference']) for row in rows) / 32
        em = sum(normalized_exact_match(row['prediction'], row['reference']) for row in rows) / 32
        require(close(values['token_f1'], f1) and close(values['em'], em), 'supervision metrics do not reproduce')
        require(values['label_contract_checks'] == 32 and values['teacherforced_token_accuracy_status'] == 'actual_logits_labels', 'actual supervision labels/accuracy not checked')
    require(evaluation['gate'] == gate(evaluation['initial'], evaluation['final']), 'supervision gate drift')
    require(all(row['gradient']['roles'][role]['preclip_norm'] > 0 and row['gradient']['roles'][role]['changed_tensors'] > 0
                for row in steps for role in ('bridge', 'lora', 'moe')), 'optimization role disconnected')

    visual_path = ROOT / 'outputs/agrimoe_visual_dependence_20261012_v2'
    visual = load(visual_path / 'result.json')
    prediction_seal = load(visual_path / 'prediction_seal.json')
    amendment = load('configs/development/agrimoe_visual_cohort_amendment_20261012_v1.json')
    prepared = load(visual_path / 'prepare.json')
    require(visual['sample_count'] == amendment['sample_count'] == 103, 'visual sample budget drift')
    require((visual_path / 'prediction_seal.json').stat().st_mtime <= (visual_path / 'result.json').stat().st_mtime, 'prediction seal late')
    require(prediction_seal['answer_scoring_performed_before_seal'] is False and visual['reference_conditioned_lm_forwards'] == 0, 'visual score-before-seal boundary')
    source = torch.load(ROOT / amendment['source_cohort']['path'], map_location='cpu', weights_only=False)
    source_ids = [sample.stage2.sample_id for sample in source['samples']]
    require(digest(ROOT / amendment['source_cohort']['path']) == amendment['source_cohort']['sha256'], 'source cohort pack changed')
    assignment = prepared['wrong_assignment']
    require(len(set(assignment.values())) == 103, 'wrong image mapping not bijective')
    eligible = [i for i, sid in enumerate(source_ids) if sid in set(amendment['ordered_sample_ids'])]
    require([source_ids[i] for i in eligible] == amendment['ordered_sample_ids'], 'visual subset order drift')
    selected = [source['samples'][i] for i in eligible]
    for target, sample in enumerate(selected):
        donor = selected[assignment[sample.stage2.sample_id]]
        require(pair_identity(sample) != pair_identity(donor), 'wrong image reused same pair')
        records = prepared['identity']['records']
        require(records[target]['visual_sha256'] != records[assignment[sample.stage2.sample_id]]['visual_sha256'],
                'wrong image reused identical visual tokens')
        require(torch.equal(sample.stage2.modality_ids.unique(), donor.stage2.modality_ids.unique()), 'wrong image modality changed')
        target_dataset = source['metadata'][eligible[target]]['dataset']
        donor_dataset = source['metadata'][eligible[assignment[sample.stage2.sample_id]]]['dataset']
        require(target_dataset == donor_dataset, 'wrong image dataset changed')
    scored, raw = {}, {}
    for arm in ('correct', 'zero_visual', 'wrong_visual'):
        path = visual_path / f'{arm}.predictions.json'
        require(digest(path) == prediction_seal['arms'][arm]['sha256'] == visual['prediction_seals'][arm]['sha256'], 'visual seal hash mismatch')
        rows = load(path)
        require([row['sample_id'] for row in rows] == amendment['ordered_sample_ids'], 'visual prediction identity drift')
        require(all(row['reference'] == sample.answer for row, sample in zip(rows, selected)), 'visual reference drift')
        raw[arm] = rows
        scored[arm] = score_prediction_rows(rows)['per_sample']
        require(balanced.token_summary(scored[arm]) == visual['metrics'][arm], 'visual score summary failed independent recomputation')
    for arm, key in [('zero_visual', 'correct_minus_no_visual'), ('wrong_visual', 'correct_minus_wrong_visual')]:
        observed, ci = independently_bootstrap(scored['correct'], scored[arm])
        recorded = visual['bootstrap']['comparisons'][key]
        require(close(observed, recorded['estimate']) and all(close(a, b) for a, b in zip(ci, recorded['ci95'])), 'visual bootstrap independent recomputation failed')
        normalize = lambda value: ' '.join(str(value).split()).casefold()
        change = sum(normalize(a['prediction']) != normalize(b['prediction']) for a, b in zip(raw['correct'], raw[arm])) / 103
        require(close(change, recorded['change_ratio']), 'visual change ratio failed')

    dense = load(output / 'dense_moe_reanalysis.json')
    dense_config = load('configs/development/agrimoe_dense_moe_reanalysis_20261012_v1.json')
    canonical_reports = {arm: load(dense_audit.checked(spec)) for arm, spec in dense_config['canonical_reports'].items()}
    contrast = paired_stratified_bootstrap(dense_audit.paired_rows(canonical_reports['token_moe']),
                dense_audit.paired_rows(canonical_reports['dense']), metric='token_f1', repeats=2000, seed=20261013)
    require(contrast == dense['token_moe_minus_dense'], 'Dense/MoE conditional contrast failed recomputation')
    require(dense['new_optimizer_updates'] == dense['new_model_forwards'] == 0 and dense['data_stream_audit']['shared_registered_deterministic_train_order_verified'], 'historical reanalysis boundary failed')
    probe = load(output / 'moe_regularizer_lifecycle_probe.json')
    require(probe['inside_context_regularizer'] > 0 and probe['after_context_regularizer'] == 0 and probe['bridge_reads_regularizer_after_route_exit'], 'lifecycle defect evidence missing')
    audit = {'status': 'AGRIMOE_DIAGNOSTICS_COMPLETION_PASS', 'supervision': completion,
        'supervision_metrics_independently_recomputed': True, 'visual_score_bootstrap_and_mapping_independently_recomputed': True,
        'dense_moe_existing_contrast_recomputed': True, 'protected_asset_count': len(protected['assets']),
        'moe_regularizer_defect_reproduced': True, 'extra_training_updates': 0, 'verification_model_forwards': 0,
        'decision': 'NO_PROMOTION_NO_TEST; prioritize a separately registered lifecycle fix and visual-alignment diagnosis',
        'scope_limits': ['Recorded teacher-forced loss/accuracy are runtime attestations, not rerun by this verifier.',
                         'Historical Dense/MoE data equality uses pinned code and reconstructed IDs, not missing runtime per-update sample traces.',
                         'All effectiveness estimates are exploratory and conditional; no new independent Test result.']}
    (output / 'completion_audit.json').write_text(json.dumps(audit, indent=2) + '\n')
    print(json.dumps({'status': audit['status'], 'protected_assets': len(protected['assets']), 'extra_updates': 0}))


if __name__ == '__main__':
    main()
