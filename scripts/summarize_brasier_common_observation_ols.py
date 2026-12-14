#!/usr/bin/env python3
"""Summarize the audited exploratory same-observation BRASIER control."""
from __future__ import annotations
import argparse,json
from pathlib import Path


def summarize(data):
    if len(data.get('scenes',[]))!=80 or data.get('stage')!='post-submission secondary exploratory analysis, not a RAGE run':
        raise ValueError('Expected all 80 audited scenes')
    lines=['# BRASIER : contrôle à observations identiques','',
           'Quarante territoires par contexte ; CORA et OLS utilisent exactement les mêmes 11 × 256 observations,',
           'les mêmes coûts et les 36 cibles. OLS est un estimateur de phase sur le plan fixé : ce contrôle',
           'ne lance ni l’acquisition active ni la règle d’arrêt de RAGE. L’analyse a été figée après soumission',
           'et avant inspection ; elle est exploratoire. H3 = 0,1 reste supposée, non calibrée.','',
           '| Contexte | Regret moyen CORA − OLS | IC corrigé référence et bootstrap | Sélections statu quo CORA / OLS | Sélections hors 11 mesurables CORA / OLS |',
           '|---|---:|---|---:|---:|']
    for context in ('forecast_day','open_season'):
        row=data['summary'][context];p=row['paired_cora_minus_ols'];c=row['methods']['conditioned'];o=row['methods']['same_observation_ols']
        if c['n']!=40 or o['n']!=40:raise ValueError('Wrong context size')
        interval=p['scene_bootstrap_interval'];s='indisponible ('+p['interval_status']+')' if interval is None else f'[{interval[0]:.6f} ; {interval[1]:.6f}]'
        lines.append(f"| {context} | {p['point_mean']:.6f} | {s} | {c['status_quo']}/40 / {o['status_quo']}/40 | {c['selected_untested']}/40 / {o['selected_untested']}/40 |")
    lines += ['', 'Une valeur négative correspond à un regret inférieur pour CORA. Les intervalles tiennent compte',
              'séparément de la référence appariée et d’un bootstrap approximatif des territoires, avec correction',
              'sur les deux contextes. Ils supposent des épisodes indépendants et un support borné. Les familles',
              'de gains et de regret sont distinctes ; un intervalle contenant zéro ne démontre pas une équivalence.','']
    for context in ('forecast_day','open_season'):
        lines.append(f'Pour {context}, classements des gains par rapport au statu quo selon la famille distincte des intervalles de référence :')
        lines.append('')
        for name,label in (('conditioned','CORA'),('same_observation_ols','OLS')):
            h=data['summary'][context]['methods'][name]['harm_counts']
            lines.append(f"- {label} : {h['harmful']} négatif(s), {h['not_harmful']} non négatif(s), {h['uncertain']} indéterminé(s).")
        lines.append('')
    return '\n'.join(lines)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--input',required=True,type=Path);p.add_argument('--output',required=True,type=Path);a=p.parse_args()
    if a.output.exists():raise ValueError('Refusing to overwrite report')
    a.output.write_text(summarize(json.loads(a.input.read_text()))+'\n')
