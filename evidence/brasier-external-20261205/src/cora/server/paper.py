"""Build local reports from recorded analyses, never execute research protocols."""
from pathlib import Path
import shutil
import subprocess
from cora.server.storage import ROOT, atomic_json, read_json


def build_report(root, analysis, coverage):
    source=analysis/'report.tex'
    source.write_text(r'''\documentclass{article}
\usepackage[T1]{fontenc}
\usepackage{graphicx,booktabs,hyperref}
\title{CORA: recorded server assessment}
\author{}
\begin{document}\maketitle
\input{paper_results.tex}
\section*{Interpretation}
The underlying server records and versioned protocol define the experimental
conditions. These tables do not establish universal superiority, graph
completeness, trajectory safety or acceptance at a conference. Native policies
are fixed. Consult the JSON statistics for paired contrasts and coverage.
\end{document}
''')
    if read_json(root/'run_manifest.json').get('pilot'):
        source.write_text(source.read_text().replace(r'\maketitle',r'\maketitle\paragraph{Resource pilot only.} Not hypothesis evidence.'))
    if not shutil.which('pdflatex'):
        atomic_json(analysis/'paper_build.json',{'state':'dependency_missing','dependency':'pdflatex',
                    'source':'report.tex','note':'Measurements and analyses are complete; install LaTeX to build PDFs.'})
        return
    for _ in range(2):
        with (analysis/'report_build.log').open('a') as log:
            subprocess.run(['pdflatex','-interaction=nonstopmode','-halt-on-error','report.tex'],
                           cwd=analysis,stdout=log,stderr=subprocess.STDOUT,check=True)
    aamas=ROOT/'paper/aamas/paper.tex'
    if coverage['complete'] and not read_json(root/'run_manifest.json').get('pilot') and aamas.exists():
        import re
        template=aamas.read_text()
        # The workspace's organization panels depict archived assessment
        # entities, not this imported run. Keep them in the historical paper
        # only; this report links its own saved-state views through the gallery.
        template=re.sub(r'\\begin\{figure\*\}.*?\\label\{fig:organization\}.*?\\end\{figure\*\}',
                        '',template,flags=re.S)
        # Copy the source assets, not the current workspace's old measured data.
        for path in aamas.parent.iterdir():
            if path.is_file() and (path.suffix in ('.cls','.bst','.bib') or path.name=='by.pdf'):
                shutil.copy2(path,analysis/path.name)
        abstract=template.split(r'\begin{abstract}',1)[1].split(r'\end{abstract}',1)[0]
        neutral=abstract.split('Existing controlled and native',1)[0]
        neutral+=' The independently versioned server assessment evaluates held-out prediction, decision regret and physical consequences under fixed controllers. Completed measurements and paired comparisons are reported without assuming superiority of active acquisition. '
        template=template.replace(abstract,neutral)
        template=template.replace(r'\input{existing_results.tex}',r'\input{paper_results.tex}')
        template=template.replace(r'\input{references.tex}',(aamas.parent/'references.tex').read_text())
        conclusion='The stated properties remain conditional on final-entity semantics, experimental identifiability and established deployment noise. The recorded assessment tables report this execution without assuming a positive result, an active-acquisition advantage or safety beyond one confirmed expected-value comparison. Interpret all outcomes against the frozen protocol and its limitations before making a scientific claim.\n\n'
        template=re.sub(r'(\\section\{Conclusion\}).*?(?=\\label\{body-end\})',
                        lambda m:m.group(1)+'\n'+conclusion,template,flags=re.S)
        template=template.replace('A separately versioned server protocol prepares more direct component, catalogue-size and controller tests without presenting unexecuted experiments as evidence.', 'A separately versioned server assessment reports component, catalogue-size and controller tests from recorded execution.')
        (analysis/'aamas.tex').write_text(template)
        for _ in range(2):
            with (analysis/'aamas_build.log').open('a') as log:
                subprocess.run(['pdflatex','-interaction=nonstopmode','-halt-on-error','aamas.tex'],
                               cwd=analysis,stdout=log,stderr=subprocess.STDOUT,check=True)
    body_pages=None
    if (analysis/'aamas.aux').exists():
        import re
        match=re.search(r'\\newlabel\{body-end\}\{\{.*?\}\{(\d+)\}',(analysis/'aamas.aux').read_text())
        if match:body_pages=int(match.group(1))
    atomic_json(analysis/'paper_build.json',{'state':'complete','body_pages':body_pages,
                'eight_page_body_limit_met':body_pages<=8 if body_pages is not None else None,'report':'report.pdf',
                'aamas': 'aamas.pdf' if (analysis/'aamas.pdf').exists() else None,
                'submission_ready':False,'note':'Imported results are inserted without generating a favorable scientific verdict; editorial review remains required.'})
