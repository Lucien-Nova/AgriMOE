#!/usr/bin/env python3
"""Aggregate the three unique Revision 6 BigEarthNet Formal results."""

from __future__ import annotations
import argparse,json
from pathlib import Path

SEEDS=(20260861,20260862,20260863)

def main() -> None:
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,required=True); parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    summaries={seed:json.loads((args.root/f'seed_{seed}'/'formal_summary.json').read_text()) for seed in SEEDS}
    records=[]
    for seed,s in summaries.items():
        e=s['evaluations']; base_m=e['baseline']['msi']; base_r=e['baseline']['rgb']; zero=e['zero_expert_3']; parent=e['r5_parent']['msi']
        spec_delta=zero['msi']['mean_language_loss']-base_m['mean_language_loss']; rgb_delta=zero['rgb']['mean_language_loss']-base_r['mean_language_loss']
        records.append({'seed':seed,'engineering_passed':s['passed'],'e3_shift':base_m['mean_expert_probability'][3]-base_r['mean_expert_probability'][3],'zero_delta':spec_delta,'specificity':spec_delta-rgb_delta,'ratio':base_m['mean_language_loss']/parent['mean_language_loss'],'entropy':base_m['routing']['normalized_entropy'],'random_delta':e['random_routing']['msi']['mean_language_loss']-base_m['mean_language_loss'],'swap_delta':e['swap_anchor_comparison']['msi']['mean_language_loss']-base_m['mean_language_loss']})
    mean=lambda k:sum(r[k] for r in records)/3
    gates={'F1_integrity':all(r['engineering_passed'] for r in records),'F2_noncollapsed':min(r['entropy'] for r in records)>=0.5,'F3_positive_e3_shift':mean('e3_shift')>0,'F4_zero_e3_specificity':sum(r['zero_delta']>0 and r['specificity']>1e-4 for r in records)>=2,'F5_r5_noninferiority':mean('ratio')<=1.05,'F6_random_damage':mean('random_delta')>=1e-4,'F7_swap_comparison_damage':mean('swap_delta')>=1e-4}
    report={'format_version':1,'stage':'R6 BigEarthNet unique Formal aggregation','records':records,'means':{k:mean(k) for k in ('e3_shift','zero_delta','specificity','ratio','entropy','random_delta','swap_delta')},'gates':gates,'passed':all(gates.values())}
    args.output.write_text(json.dumps(report,indent=2)+'\n')
    if not report['passed']: raise RuntimeError('R6 BigEarthNet Formal failed')
if __name__=='__main__': main()
