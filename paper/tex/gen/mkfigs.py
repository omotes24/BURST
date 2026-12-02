# mkfigs.py -- typeset every figure of the paper alone, with the class and the preamble of the paper, and write figs/pdf/<name>.pdf and figs/pdf/bb.tex.
#   main.tex includes these PDF files instead of typesetting the TikZ / pgfplots sources on every run (see preamble.tex): the document compiles about four times faster,
#   and the figures do not depend on the version of TikZ on the machine that compiles the paper.
#   Each PDF page is exactly the box that the source produces inside the paper (same fonts, same size), so the layout of the paper is the same with either setting.
#   usage: python3 gen/mkfigs.py [name ...] [--map <dvipdfmx font map, e.g. ptex-haranoaji.map>]
#   Run it after main.tex has been typeset once (the method figure reads two equation numbers from main.aux) and again whenever a figure source or one of those numbers changes.
#   needs: platex, dvipdfmx, pdfinfo
import os, re, subprocess, sys, shutil
HERE = os.path.dirname(os.path.abspath(__file__)); OUT = os.path.dirname(HERE); TMP = os.path.join(HERE, '_figbuild'); PDF = os.path.join(OUT, 'figs', 'pdf')
# name -> how the source is set in the paper: 'row' = panels spread over the width of the text, 'pic' = one picture at its own width, 'par' = a centred picture with its legend on the next line
FIGS = {'fig_teaser': 'pic', 'fig_hist': 'pic', 'fig_method': 'pic', 'fig_shift': 'pic', 'fig_desc': 'pic', 'fig_sym': 'pic', 'fig_score': 'pic', 'fig_blk': 'par', 'fig_amp256': 'par', 'fig_prof5': 'par'}
args = sys.argv[1:]; fmap = None
if '--map' in args: i = args.index('--map'); fmap = args[i + 1]; del args[i:i + 2]
names = args or list(FIGS); assert all(n in FIGS for n in names), names
assert os.path.isfile(os.path.join(OUT, 'main.aux')), 'typeset main.tex once first (main.aux holds the equation numbers that the method figure cites)'
os.makedirs(TMP, exist_ok=True); os.makedirs(PDF, exist_ok=True)
DRIVER = r'''\documentclass[MIRU,submit]{miru2025j}
\input{preamble}
\figpdffalse
\usepackage{xr}\externaldocument{main}
\begin{document}
\pagestyle{empty}
\setbox0%(body)s
\newwrite\dpout\immediate\openout\dpout=\jobname.dp \immediate\write\dpout{\the\dp0}\immediate\closeout\dpout
\paperwidth=\wd0 \paperheight=\dimexpr\ht0+\dp0\relax
\hoffset=-1in \voffset=-1in
\shipout\vbox{\special{papersize=\the\paperwidth,\the\paperheight}\hbox{\box0}}
\end{document}
'''
# the box is built exactly as the paper builds it, so that its width, height and depth (kept in bb.tex) are those of the figure set from its source
BODY = {'row': r'\hbox to\textwidth{\ignorespaces\input{figs/%s}\unskip}', 'pic': r'\hbox{\ignorespaces\input{figs/%s}\unskip}', 'par': r'\vbox{\hsize=\textwidth\centering\input{figs/%s}\par}'}
def run(cmd):
    r = subprocess.run(cmd, cwd=OUT, capture_output=True, text=True)
    if r.returncode != 0: sys.exit('FAILED: ' + ' '.join(cmd) + '\n' + (r.stdout + r.stderr)[-1500:])
for n in names:
    open(os.path.join(TMP, n + '.tex'), 'w', encoding='utf-8').write(DRIVER % {'body': BODY[FIGS[n]] % n})
    for _ in range(2): run(['platex', '-interaction=nonstopmode', '-halt-on-error', f'-output-directory={TMP}', os.path.join(TMP, n + '.tex')])      # twice: the legends of the plots are read from the aux file
    log = open(os.path.join(TMP, n + '.log'), encoding='utf-8', errors='replace').read(); assert 'Output written on' in log and '(1 page' in log, n
    assert 'LaTeX Warning: Reference' not in log, n + ': undefined reference (typeset main.tex first)'
    run(['dvipdfmx', '-q'] + (['-f', fmap] if fmap else []) + ['-o', os.path.join(PDF, n + '.pdf'), os.path.join(TMP, n + '.dvi')])
    shutil.copy2(os.path.join(TMP, n + '.dp'), os.path.join(PDF, n + '.dp'))                                    # the depth of the box (the part below the baseline), e.g. 12.3pt
bb = []
for n in FIGS:
    f = os.path.join(PDF, n + '.pdf'); assert os.path.isfile(f), f
    info = subprocess.run(['pdfinfo', f], capture_output=True, text=True).stdout; m = re.search(r'Page size:\s+([\d.]+) x ([\d.]+) pts', info); assert m and re.search(r'Pages:\s+1\b', info), n
    dp = open(os.path.join(PDF, n + '.dp')).read().strip(); assert re.fullmatch(r'[\d.]+pt', dp), (n, dp)
    bb.append(f'\\expandafter\\def\\csname figbb@{n}\\endcsname{{0 0 {m.group(1)} {m.group(2)}}}\\expandafter\\def\\csname figdp@{n}\\endcsname{{{dp}}}')
    print(f'{n:14s} {float(m.group(1)) / 72 * 25.4:6.1f} x {float(m.group(2)) / 72 * 25.4:5.1f} mm  {os.path.getsize(f) // 1024:4d} kB')
open(os.path.join(PDF, 'bb.tex'), 'w', encoding='utf-8').write('% written by gen/mkfigs.py: the size of every figs/pdf/<name>.pdf in big points (so that no bounding-box program has to run) and the depth of the box it replaces\n' + '\n'.join(bb) + '\n')
shutil.rmtree(TMP); print('written', len(names), 'figures and figs/pdf/bb.tex')
