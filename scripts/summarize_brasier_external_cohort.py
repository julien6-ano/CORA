#!/usr/bin/env python3
"""Summarize already audited BRASIER external comparison results."""
from __future__ import annotations
import argparse,json,statistics
from pathlib import Path


NAMES={'conditioned':'CORA (H3 supposée)','best_observed':'Meilleure testée prudente',
       'point_estimate':'Estimation ponctuelle','status_quo':'Statu quo','rage_budgeted':'RAGE plafonné',
       'alieva_single_phase':'Design transductif inspiré d’Alieva','od_linbai':'OD-LinBAI',
       'sequential_halving':'Sequential Halving','zhu':'Zhu adapté'}
EXTERNAL=('rage_budgeted','alieva_single_phase','od_linbai','sequential_halving')


def format_interval(interval):
    return 'indisponible' if interval is None else f'[{interval[0]:.6f} ; {interval[1]:.6f}]'


def summarize(primary,secondary,replay):
    if len(primary.get('scenes',[]))!=80 or len(secondary.get('scenes',[]))!=80:raise ValueError('Exactly 80 audited scenes required')
    if replay.get('status')!='pass':raise ValueError('Frozen-source replay did not pass')
    lines=['# Comparaison externe indépendante BRASIER','',
           'Quarante territoires par contexte ; unités appariées entre méthodes, plafond de 2 816 épisodes par méthode,',
           'soit pour CORA 256 observations de chacune des 11 organisations mesurables ; d’autres méthodes',
           'peuvent utiliser moins que ce plafond. La banque de référence séparée comporte 4 096 épisodes',
           'par organisation ; son coût est distinct. Par territoire, la banque physique complète comprend',
           '11 × 2 816 épisodes d’observation et 36 × 4 096 épisodes de référence ; elle sert aux relectures',
           'de toutes les méthodes et dépasse donc le budget de chacune. H3 = 0,1 reste supposée ;',
           'les bornes requièrent aussi le support [0,1] et l’indépendance des épisodes. Il ne s’agit pas',
           'd’une garantie de sécurité par trajectoire. Les adaptations ne reprennent pas automatiquement',
           'les garanties des algorithmes publiés.','',
           'L’oracle estimé sur la référence est bruité : le maximum peut biaiser les regrets absolus vers le haut.',
           'Les comparaisons appariées ci-dessous annulent ce terme ; les intervalles intègrent l’incertitude',
           'de référence simultanée (risque 0,01) et un bootstrap apparié approximatif des territoires',
           '(risque 0,04). Chaque ensemble de cibles est corrigé séparément pour huit comparaisons :',
           'quatre baselines dans chacun des deux contextes. Les catégories de gains nuisibles utilisent',
           'une autre famille d’intervalles de référence et ne sont pas des tests de supériorité.','']
    for context in ('forecast_day','open_season'):
        scenes=[r for r in primary['scenes'] if r['context']==context]
        if len(scenes)!=40:raise ValueError('Wrong context count')
        lines += [f'## {context}','', '| Méthode | Gain net moyen de référence | Regret moyen de référence | Statu quo | Sélection hors des 11 bras mesurables |',
                  '|---|---:|---:|---:|---:|']
        for name in ('conditioned','best_observed','point_estimate',*EXTERNAL):
            v=[s['views']['all_36']['methods'][name] for s in scenes]
            lines.append(f"| {NAMES[name]} | {statistics.mean(x['net_gain_reference_point'] for x in v):.6f} | {statistics.mean(x['regret_reference_point'] for x in v):.6f} | {sum(x['abstention'] for x in v)}/40 | {sum(x['untested'] for x in v)}/40 |")
        lines += ['', 'La colonne « Statu quo » compte tous les choix de l’organisation initiale : ce choix ne',
                  'signifie pas nécessairement une abstention explicite par prudence. OD-LinBAI et Sequential',
                  'Halving ne peuvent recommander que les 11 organisations mesurables, alors que CORA, RAGE',
                  'et le design inspiré d’Alieva peuvent sélectionner les 36.','',
                  '| Différence de regret CORA − comparateur | Moyenne estimée | IC corrigé, bootstrap et référence | Statut |',
                  '|---|---:|---|---|']
        for name in EXTERNAL:
            x=primary['summaries'][context]['all_36'][name]
            lines.append(f"| {NAMES[name]} | {x['point_mean']:.6f} | {format_interval(x['scene_bootstrap_interval'])} | {x['interval_status']} |")
        lines += ['', 'Nombre effectif de requêtes (minimum–maximum sur les territoires ; temps d’analyse',
                  'local distinct du coût de simulation) :']
        for name in EXTERNAL:
            calls=[s['views']['all_36']['decisions'][name]['queries'] for s in scenes]
            seconds=[s['views']['all_36']['decisions'][name]['wall_seconds'] for s in scenes]
            lines.append(f"- {NAMES[name]} : {min(calls)}–{max(calls)} requêtes ; temps médian de sélection {statistics.median(seconds):.3f} s.")
        lines += ['', 'Une valeur négative indique un regret moindre pour CORA. Un intervalle couvrant zéro ne démontre pas l’équivalence.','']
        for name in ('conditioned',*EXTERNAL):
            vals=[s['views']['all_36']['methods'][name]['harm'] for s in scenes]
            lines.append(f"- {NAMES[name]} : {vals.count('harmful')} gain(s) négatif(s) établi(s), {vals.count('not_harmful')} non négatif(s) établi(s), {vals.count('uncertain')} indéterminé(s) selon la famille d’intervalles de référence séparée.")
        lines += ['', '### Sensibilité : 11 cibles communes, budget principal de 2 816 épisodes','',
                  'Toutes les méthodes et l’oracle sont restreints aux 11 organisations mesurables.',
                  'Cette analyse secondaire est corrigée séparément de la vue principale à 36 cibles.','',
                  '| Différence de regret CORA − comparateur | Moyenne estimée | IC corrigé, bootstrap et référence | Statut |',
                  '|---|---:|---|---|']
        for name in EXTERNAL:
            x=primary['summaries'][context]['common_11'][name]
            lines.append(f"| {NAMES[name]} | {x['point_mean']:.6f} | {format_interval(x['scene_bootstrap_interval'])} | {x['interval_status']} |")
        lines.append('')
    lines += ['## Zhu : analyse secondaire à 256 épisodes','',
              'Avenant scellé après soumission et avant inspection. Toutes les méthodes et l’oracle sont',
              'restreints aux 11 cibles communes. Il s’agit d’une analyse exploratoire, distincte du protocole',
              'principal, corrigée séparément pour dix comparaisons : cinq baselines dans deux contextes.','']
    for context in ('forecast_day','open_season'):
        lines += [f'### {context}','', '| Différence de regret CORA − comparateur | Moyenne estimée | IC corrigé, bootstrap et référence | Statut |',
                  '|---|---:|---|---|']
        for name,x in secondary['summaries'][context].items():
            lines.append(f"| {NAMES[name]} | {x['point_mean']:.6f} | {format_interval(x['scene_bootstrap_interval'])} | {x['interval_status']} |")
        lines.append('')
    lines += ['## Reproduction','',
              f"Une unité complète a été rejouée depuis les sources gelées avec les mêmes graines ; audit : **{replay['status']}**, tolérance {replay['tolerance']:g}.",
              'Cette vérification teste la reproductibilité de cette unité et ne constitue pas un nouveau territoire indépendant.','']
    return '\n'.join(lines)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--primary',required=True,type=Path);p.add_argument('--secondary',required=True,type=Path)
    p.add_argument('--replay',required=True,type=Path);p.add_argument('--output',required=True,type=Path);a=p.parse_args()
    if a.output.exists():raise ValueError('Refusing to overwrite report')
    text=summarize(*(json.loads(x.read_text()) for x in (a.primary,a.secondary,a.replay)))
    a.output.write_text(text+'\n')
