"""Fixed expanded-data integrity smoke, not a performance/selection experiment."""
from scripts import agrimoe_bounded_checkpoint_v7 as shared

TRIAL = 'agrimoe_expanded_contract_20261022_v1'
TRAIN_INDICES = tuple(range(16)) + tuple(range(256, 272))
DEV_INDICES = tuple(range(0, 192, 16))
BUDGET = {'optimizer_updates': 16, 'backward_calls': 64, 'training_lm_forwards': 64,
          'stage2_forwards': 148, 'generation_requests': 84, 'generation_lm_forwards_max': 8064}
TRAINING = {'updates_per_arm': 8, 'exposures_per_arm': 32, 'seed': 20261040,
            'bridge_lora_lr': 1e-5, 'residual_lr': 1e-3, 'semantic_weight': 0.1,
            'weight_decay': 0.01, 'clip': 1.0, 'accumulation': 4,
            'micro_batch': 1, 'max_answer_tokens': 256, 'checkpoint': 'fixed_final_8'}
GENERATION = {'max_new_tokens': 96, 'min_new_tokens': 2, 'do_sample': False, 'batch_size': 1}
SEALED = ('registration.json', 'provenance.json', 'private_raw_generations.json',
          'private_step_reports.json', 'private_target_receipts.json',
          'private_semantic_receipts.json', 'private_visual_receipts.json',
          'private_semantic_targets.pt', 'request_trace.json', 'runtime.json',
          'control.pt', 'candidate.pt')


def validate(config, ready=False):
    out = shared.validate_common(config, TRIAL, 'agrimoe.expanded_contract.v1', ready)
    shared.require(set(config) == {'schema', 'experiment_id', 'output_dir', 'controller_plan',
        'execution_enabled', 'approved_by_user', 'authorization_reference', 'resource',
        'budget', 'training', 'generation', 'bindings', 'source_tree_sha256', 'expanded_pack'}, 'Config fields')
    shared.require(config['budget'] == BUDGET and config['training'] == TRAINING
                   and config['generation'] == GENERATION, 'Fixed contract differs')
    shared.require(config['expanded_pack'] == {
        'path': 'outputs/agrimoe_expanded_residual_pack_20261022_v1/pack.pt',
        'sha256': '89f7f9acf493ee3bccf25331a39f6f78e7f9dd9109ad8e517adb6f9e1886263a'},
        'Expanded pack binding differs')
    return out


def checked_pack(config):
    from agrimoe.data.mmap_cache import load_private_mmap_cache
    path = shared.legacy.checked(config['expanded_pack'])
    pack = load_private_mmap_cache(path)
    shared.require(len(pack['train']) == 512 and len(pack['development']) == 192,
                   'Expanded partition count')
    shared.require(pack['metadata']['development_previously_consumed'] is True
                   and pack['metadata']['independent_confirmation'] is False, 'Consumed Development scope')
    return pack


def semantic_spec(pack, tokenizer):
    metadata = pack['metadata']['train']
    shared.require(len(metadata) == 512, 'Train semantic count')
    classes = {source: sorted({r['entity'] for r in metadata if r['source'] == source})
               for source in ('cddm', 'plantexpertvqa')}
    shared.require(classes == pack['metadata']['classes']
                   and all(len(v) == 8 for v in classes.values()), 'Train-only eight classes')
    ids = {source: [tokenizer.encode(v, add_special_tokens=False) for v in values]
           for source, values in classes.items()}
    shared.require(all(row and all(type(i) is int and i >= 0 for i in row)
                       for rows in ids.values() for row in rows), 'Semantic tokenizer IDs')
    return {'classes': classes, 'token_ids': ids}
