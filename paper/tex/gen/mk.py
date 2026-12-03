# mk.py -- numbers, table bodies and the data figures of the paper (method: BURST = the score with the transposed unit), written from data/*.json (copied from the GPU server; md5 checked below).
#   Server names of the image splits: test2 = test, testc = test'.  "ours" in sum_tra.json = the score with the transposed unit (server row o:transp).
#   data: sum_tra.json, sum_tra_pairs2.json (code/sx_r_sum.py: stored test scores re-tabulated with the transposed unit as the reference row; values rounded to one decimal, half up),
#         fig_tra.json (sx_r_fig.py), devslim.json (sx_r_dev.py / sx_r_devsum.py / sx_r_slim.py: val1 | val2, bank of 5,000 train images), mv2.json (sx_r_mv.py: train images),
#         eqsum.json (sx_r_eq.py), blkslim.json (sx_r_blk.py), blkrule.json (the block rule with the transposition alone), fullval.json (full bank on val1 | val2),
#         bench.json and sum_pass.json (time; the pass is the same for every unit of length)
#         summary_m.json (sx_m_sum.py: val1 | val2 with the noise level of the pass changed, and with units made from colour transformations)
#         testd.json, testd_pairs.json (the confirmation split, server name testd: drawn after the method was fixed and evaluated once), testd_sets.json (its images per data file)
#         prior_pairs_test.json (per-pair AUROC of the ten prior methods and of the trained configuration on the test split: the stored values of runs/sx/e_paper/vs_test2.json),
#         cfs_pairs_test.json (per-pair AUROC and FPR95 of the two heads of CFS on the test split, from the per-image scores of the CFS re-run; same functions as code/sx_r_sum.py),
#         burst_pairs_test.json (per-pair AUROC and FPR95 of BURST and of the score without the unit on the test split at full precision, from the stored per-image terms; nothing scored anew)
#         u256.json (supplement S.4: ImageNet-1K at 256x256 with the ADM model; runs/sx/u/paper_u256.json of the GPU server, written by code/sx_u_paper.py from the results of PROTOCOL_U.md)
#         u256_amp.json (supplement S.4, figure: the amplitude profile of that model; runs/sx/u/amp256.json of the GPU server, written by code/sx_u_amp.py from the stored features)
#         prof5.json (supplement S.2, figure: the amplitude profiles of the five ID models; runs/sx/prof5.json of the GPU server, written by code/sx_s2_prof.py from the stored features)
#         t1time.json (Table 1, seconds per image: runs/sx/t1time.json of the GPU server, code/sx_t1_time.py; every row fp32)
#         t2time.json (Table 1 and Table S5: BURST and CFS timed under the same conditions as the other rows, CFS with its pass stopped after the last block it reads;
#                     runs/sx/t2time.json of the GPU server, code/sx_t2_time.py, PROTOCOL_SX.md addendum T2); the pass fractions and the inference time of Section 5.5
#   writes ../numbers.tex, the table bodies of the main text (tab_main, tab_unit, tab_ctrl), the table bodies of the supplement (supp_*.tex, tab_parts.tex) and the data figures (figs/fig_hist_*, fig_blk, fig_rho, fig_pairs).
#   The schematic figures (figs/fig_shift.tex, fig_desc.tex, fig_sym.tex, fig_score.tex) are written by hand; the numbers under the eight symmetries come from here (\nSymMin...).
import json, os, math, hashlib
from decimal import Decimal, ROUND_HALF_UP
HERE = os.path.dirname(os.path.abspath(__file__)); OUT = os.path.dirname(HERE); D = os.path.join(OUT, 'data'); J = lambda n: json.load(open(f'{D}/{n}.json'))
for fn, m in (('sum_tra', 'e60668e3484e219f31e7dad15435ebee'), ('sum_tra_pairs2', '5948dc463086965c536c92c7ec1aac97'), ('fig_tra', 'e9a5a7a28777671d481891286b0343d9'), ('devslim', '7152b252148be642345dc15287e02904'),
              ('mv2', '40561d3a2d4eb38a545e2e28b87ef0b9'), ('eqsum', 'd5ccc1bd7af1eccbb621d232a9323d6c'), ('blkslim', 'e3eb9874f26bd2400c2e2e8721bb84db'), ('fullval', '61ee2017c6bcbb1295d17b141ce8297c'), ('summary_m', 'edd1c3d259f31b89495114d9f9b5463d'), ('col_ids', 'a76f1bd8516a01acd7f63150d2e408ac')):
    assert hashlib.md5(open(f'{D}/{fn}.json', 'rb').read()).hexdigest() == m, fn
for fn, m in (('prior_pairs_test', 'bc49196e2ed247c08eb7f151eb181207'), ('cfs_pairs_test', '0cb6045d660a587552eee9c230030fe0'), ('burst_pairs_test', 'd9416d20ed0cecc46e2557281ea1901c')):   # per-pair values on the test split (supplement)
    assert hashlib.md5(open(f'{D}/{fn}.json', 'rb').read()).hexdigest() == m, fn
for fn, m in (('testd', 'bf778c72335a8f161c67191057b94daa'), ('testd_pairs', '04bef953782067d6cb21df6828b751cd'), ('testd_sets', '1b5ea985a0da1d1523fe5f61e80c5410')):   # the confirmation split
    assert hashlib.md5(open(f'{D}/{fn}.json', 'rb').read()).hexdigest() == m, fn
S = J('sum_tra'); P = J('sum_tra_pairs2'); FD = J('fig_tra'); DV = J('devslim'); MV2 = J('mv2'); EQ = J('eqsum'); BLK = J('blkslim'); SK = J('fullval'); SM = J('summary_m'); B = J('bench'); PASS = J('sum_pass')
TAGS = ['edmc10', 'l6svhn', 'dpceleba', 'in64', 'fmnist']
NAME = {'edmc10': 'CIFAR-10', 'l6svhn': 'SVHN', 'dpceleba': 'CelebA', 'in64': 'ImageNet-64', 'fmnist': 'FashionMNIST'}; SID = {'edmc10': 'Cten', 'l6svhn': 'Svhn', 'dpceleba': 'Celeb', 'in64': 'In', 'fmnist': 'Fm'}
IDD = {'edmc10': 'cifar10_test', 'l6svhn': 'svhn_test', 'dpceleba': 'celeba_test', 'in64': 'in64_imagenet_test', 'fmnist': 'g32_fmnist_test'}
NAT = {'edmc10': ['svhn_test', 'textures', 'celeba_test', 'tin_val', 'lsun_fix', 'imagenet_fix', 'imagenet32_val', 'places365_val', 'cifar100_test'],
       'l6svhn': ['cifar10_test', 'cifar100_test', 'celeba_test', 'textures', 'tin_val', 'lsun_fix', 'imagenet_fix', 'imagenet32_val', 'places365_val'],
       'dpceleba': ['cifar10_test', 'cifar100_test', 'svhn_test', 'textures', 'tin_val', 'lsun_fix', 'imagenet_fix', 'imagenet32_val', 'places365_val'],
       'in64': ['in64_ssb_hard', 'in64_ninco', 'in64_inaturalist', 'in64_textures', 'in64_openimage_o', 'in64_places365', 'in64_celeba_test'],
       'fmnist': ['g32_mnist_test', 'g32_kmnist_test', 'g32_omniglot_eval', 'g32_notmnist']}
SETN = {'svhn_test': 'SVHN', 'textures': 'Textures', 'celeba_test': 'CelebA', 'tin_val': 'Tiny-ImageNet', 'lsun_fix': 'LSUN', 'imagenet_fix': 'ImageNet',
        'imagenet32_val': 'ImageNet32', 'places365_val': 'Places365', 'cifar100_test': 'CIFAR-100', 'cifar10_test': 'CIFAR-10',
        'in64_ssb_hard': 'SSB-hard', 'in64_ninco': 'NINCO', 'in64_inaturalist': 'iNaturalist', 'in64_textures': 'Textures', 'in64_openimage_o': 'OpenImage-O',
        'in64_places365': 'Places365', 'in64_celeba_test': 'CelebA', 'g32_mnist_test': 'MNIST', 'g32_kmnist_test': 'KMNIST', 'g32_omniglot_eval': 'Omniglot',
        'g32_notmnist': 'notMNIST', 'synth_noise': '一様ノイズ', 'synth_const': '定数画像', 'g32_synth_noise': '一様ノイズ', 'g32_synth_const': '定数画像'}
PRIOR = ['NLL', 'IC-png', 'IC-j2k', 'TT', 'MSMA*', 'DiffPath', 'GEPC', 'EigenScore', 'CFS', 'CFS-kNN']
LABEL = {'NLL': 'NLL(尤度)', 'IC-png': 'IC(PNG)', 'IC-j2k': 'IC(JPEG2000)', 'TT': 'TT', 'MSMA*': 'MSMA型', 'DiffPath': 'DiffPath', 'GEPC': 'GEPC', 'EigenScore': 'EigenScore',
         'RotCls4': '参考：回転の予測(ResNet-18)', 'CFS': 'CFS', 'CFS-kNN': 'CFS(kNN ヘッド)'}
SHORT = {'NLL': 'NLL', 'IC-png': 'IC-PNG', 'IC-j2k': 'IC-J2K', 'TT': 'TT', 'MSMA*': 'MSMA型', 'DiffPath': 'DiffPath', 'GEPC': 'GEPC', 'EigenScore': 'EigenScore', 'CFS': 'CFS', 'CFS-kNN': 'CFS-kNN'}
CITE = {'NLL': 'song2021score', 'IC-png': 'serra2020input', 'IC-j2k': 'serra2020input', 'TT': 'nalisnick2019typ', 'MSMA*': 'mahmood2021msma', 'DiffPath': 'heng2024diffpath',
        'GEPC': 'alexis2026gepc', 'EigenScore': 'shoushtari2026eigenscore', 'RotCls4': 'hendrycks2019ss', 'CFS': 'rouzoumka2026cfs', 'CFS-kNN': 'rouzoumka2026cfs'}
PASSES = {'NLL': '128+128', 'IC-png': '128+128', 'IC-j2k': '128+128', 'TT': '128+128', 'MSMA*': '20', 'DiffPath': '10', 'GEPC': '14', 'EigenScore': '180', 'RotCls4': '4', 'CFS': '1', 'CFS-kNN': '1'}

def rd(v, n=1): return str(Decimal(repr(float(v))).quantize(Decimal(1).scaleb(-n), rounding=ROUND_HALF_UP))
def sg(v, n=1): s = rd(abs(v), n); return s if float(s) == 0 else ('+' if v > 0 else '-') + s
f2 = lambda v: rd(v, 2); mean = lambda v: sum(v) / len(v)
def sig2(v):                                         # two significant digits, no exponent (seconds per image)
    d = Decimal(repr(float(v))); return format(d.quantize(Decimal(1).scaleb(d.adjusted() - 1), rounding=ROUND_HALF_UP), 'f')
W = {}; NUM = {}
def num(name, val): assert name.isalpha() and name not in NUM, name; NUM[name] = val
T = S['test2']['rows']; O = S['test2']['ours']; TC = S['testc']['rows']; OC = S['testc']['ours']

# ---------------------------------------------------------------- numbers of the text: test and test'
for q, o, R in (('T', O, T), ('C', OC, TC)):
    num(f'Ours{q}', rd(o['mean'])); num(f'OursLo{q}', rd(o['ci'][0])); num(f'OursHi{q}', rd(o['ci'][1])); num(f'Ud{q}', rd(o['vflip_mean'])); num(f'Hf{q}', rd(o['hflip_mean'])); num(f'Fpr{q}', rd(o['fpr_mean']))
    for nm, r in (('Prior', 'CFS-kNN'), ('Diag', 'CFS'), ('Trained', 'A trained'), ('NoUnit', 'no orbit'), ('Seven', 'all7'), ('Local', 'nn10'), ('LocalH', 'nnh'), ('UHf', 'o:hflip'), ('UVf', 'o:vflip'), ('URot', 'o:rot180'), ('UCfour', 'o:C4'), ('USwap', 'o:swap')):
        x = R[r]; num(f'{nm}{q}', rd(x['mean'])); num(f'{nm}Ud{q}', rd(x['vflip_mean'])); num(f'{nm}Fpr{q}', rd(x['fpr_mean'])); num(f'{nm}Hf{q}', rd(x['hflip_mean']))
        num(f'Gap{nm}{q}', rd(abs(x['d5'][0]))); num(f'Gap{nm}Lo{q}', rd(x['d5'][1])); num(f'Gap{nm}Hi{q}', rd(x['d5'][2])); w = x['wtl']; num(f'{nm}Win{q}', str(w[0])); num(f'{nm}Tie{q}', str(w[1])); num(f'{nm}Loss{q}', str(w[2]))
    for i, t in enumerate(TAGS):
        num(f'Ours{SID[t]}{q}', rd(o['ids'][i])); num(f'Trained{SID[t]}{q}', rd(R['A trained']['ids'][i])); num(f'Ud{SID[t]}{q}', rd(o['vflip'][i])); num(f'Hf{SID[t]}{q}', rd(o['hflip'][i])); num(f'NoUnit{SID[t]}{q}', rd(R['no orbit']['ids'][i]))
assert T['all7']['d5'][1] > 0 and T['all7']['mean'] < O['mean'] and T['no orbit']['mean'] < O['mean'] and T['o:hflip']['mean'] < T['no orbit']['mean']
num('RotT', rd(T['RotCls4']['mean'])); num('RotUdT', rd(T['RotCls4']['vflip_mean'])); num('EigenUdT', rd(T['EigenScore']['vflip_mean'])); num('PriorFprBestT', rd(min(T[r]['fpr_mean'] for r in PRIOR))); num('GepcT', rd(T['GEPC']['mean']))
for i, t in enumerate(TAGS): num(f'PriorBest{SID[t]}T', rd(max(T[r]['ids'][i] for r in PRIOR)))
num('DiffPathSvhnT', rd(T['DiffPath']['ids'][1])); num('DiffPathInT', rd(T['DiffPath']['ids'][3])); num('NllFmT', rd(T['NLL']['ids'][4])); num('UVfSvhnT', rd(T['o:vflip']['ids'][1])); num('UHfFmT', rd(T['o:hflip']['ids'][4]))
assert O['fpr_mean'] < 0.5 * min(T[r]['fpr_mean'] for r in PRIOR)
LOSS = [(t, o, e['b']) for t in TAGS for o, e in P[t].items() if o != '__hflip' and e['b'][2] in ('l', 'x')]; num('NLossPairs', str(len(LOSS))); num('NLossSvhn', str(sum(1 for t, o, b in LOSS if t == 'l6svhn')))
num('CfsKnnCelebInT', rd(P['in64']['in64_celeba_test']['k'][0])); assert P['in64']['in64_celeba_test']['k'][0] < 50   # the kNN head of CFS ranks CelebA as more in-distribution than ImageNet-64
for nm, (t, o) in (('PairCHund', ('edmc10', 'cifar100_test')), ('PairSsb', ('in64', 'in64_ssb_hard')), ('PairNinco', ('in64', 'in64_ninco')), ('PairInat', ('in64', 'in64_inaturalist'))): num(f'{nm}T', rd(P[t][o]['o']))
# time (GPU, ms per image, batch 128): the pass and the search do not depend on which transformation gave the unit
sr = lambda t: B[t]['f'] + B[t]['z']
assert hashlib.md5(open(f'{D}/t2time.json', 'rb').read()).hexdigest() == 'c0c45b0eb6963b0a8b72c5d22bc44769', 't2time'
TT2 = J('t2time'); FR2 = TT2['fraction_mean']                                                     # BURST and CFS under the same conditions (PROTOCOL_SX.md, addendum T2)
assert all(c['stop_vs_full_diag_maxabs'] == 0 and c['stop_vs_full_knn_maxabs'] == 0 for c in TT2['check'].values())                  # CFS stopped = CFS with the full pass
assert all(TT2['runs'][t]['env']['fp16'] == '0' and TT2['runs'][t]['env']['gpu'] == 'NVIDIA GeForce RTX 2080 Ti' for t in TAGS) and TT2['runs']['u256']['env']['fp16'] == '1'
assert all(abs(FR2[k] - mean([TT2['fraction'][t][k] for t in TAGS])) < 1e-12 for k in FR2) and all(abs(TT2['mean'][k] - mean([TT2['sec'][t][k] for t in TAGS])) < 1e-12 for k in TT2['mean'])
num('PassX', rd(FR2['bpass_over_full'], 2)); num('PassXMin', rd(min(TT2['fraction'][t]['bpass_over_full'] for t in TAGS), 2)); num('PassXMax', rd(max(TT2['fraction'][t]['bpass_over_full'] for t in TAGS), 2))
num('AllX', rd(FR2['burst_over_full'], 2)); num('PassCfs', rd(FR2['cpass_over_full'], 2))
num('AllKnn', rd(mean([B[t]['knn_full'] / B[t]['full'] for t in TAGS]), 2)); num('SearchShareMax', rd(100 * max(sr(t) / B[t]['ours_X'] for t in TAGS), 0)); num('SearchShareMin', rd(100 * min(sr(t) / B[t]['ours_X'] for t in TAGS), 0))
num('DimFMin', rd(min(S['dims'][t]['f'] for t in TAGS), 0)); num('DimFMax', rd(max(S['dims'][t]['f'] for t in TAGS), 0)); num('DimZMin', rd(min(S['dims'][t]['z'] for t in TAGS), 0)); num('DimZMax', rd(max(S['dims'][t]['z'] for t in TAGS), 0))
num('NzMin', str(min(S['blocks'][t][2] + 1 for t in TAGS))); num('NzMax', str(max(S['blocks'][t][2] + 1 for t in TAGS)))

# ---------------------------------------------------------------- Table 1: top, the confirmation split (images unused in the study, one evaluation: the two heads of CFS and BURST); bottom, the other eight prior methods and the trained reference (test split only)
CDm = J('testd'); ODm = CDm['BURST']; OTH = PRIOR[:8]; assert PRIOR[8:] == ['CFS', 'CFS-kNN'] and CDm['n_pairs'] == 51
COLS = [('ids', 0), ('ids', 1), ('ids', 2), ('ids', 3), ('ids', 4), ('mean', None), ('vflip_mean', None), ('fpr_mean', None)]
def col(r, c): x = (ODm if r is None else (CDm['rows'][r] if r in ('CFS', 'CFS-kNN') else T[r]))[c[0]]; return float(x if c[1] is None else x[c[1]])
best = {c: (min if c[0] == 'fpr_mean' else max)(col(r, c) for r in PRIOR) for c in COLS}        # best prior value of a column: CFS on the confirmation split, the other eight methods on the test split
def cell(r, c, mark):
    v = col(r, c); s = rd(v)
    if r is None: lower = c[0] == 'fpr_mean'; return f'\\cellcolor{{firstblue}}\\textbf{{{s}}}' if ((v <= best[c]) if lower else (v >= best[c])) else s
    return s + ('$^{\\dagger}$' if mark and v == best[c] else '')
assert hashlib.md5(open(f'{D}/t1time.json', 'rb').read()).hexdigest() == '14b9b593d8f482c180f5553ac08256db', 't1time'
TT1 = J('t1time'); SEC = dict(TT1['mean'])                                                       # seconds per image, mean over the five ID models (PROTOCOL_SX.md, addendum T1)
assert set(SEC) == set(PRIOR) | {'BURST'} and all(abs(TT1['nfe'][t]['dp'] - 10) < 1e-9 and abs(TT1['nfe'][t]['ms'] - 20) < 1e-9 and abs(TT1['nfe'][t]['gepc'] - 14) < 1e-9 and abs(TT1['nfe'][t]['eig'] - 180) < 1e-9 and abs(TT1['nfe'][t]['nll'] - 128) < 1e-9 and abs(TT1['vjp'][t] - 128) < 1e-9 and abs(TT1['nfe'][t]['diag'] - 1) < 1e-9 for t in TAGS)
assert all(abs(TT1['sec'][t]['BURST'] - B[t]['ours_X'] / 1000) < 1e-12 for t in TAGS)
SEC.update({'CFS': TT2['mean']['cfs_diag'], 'CFS-kNN': TT2['mean']['cfs_knn'], 'BURST': TT2['mean']['burst']})                        # addendum T2: fp32 like every other row; CFS as proposed (the whole pass)
sec_ = lambda r: sig2(SEC[r])
L = ['% written by gen/mk.py: AUROC (%); top: confirmation split (data/testd.json); bottom: test split (data/sum_tra.json); the last column: seconds per image, mean over the five ID models, fp32 (data/t1time.json; BURST and CFS: data/t2time.json)']
L.append('\\multicolumn{11}{@{}l}{確認用の画像(本研究で一度も使っていない画像. 手法を固定したあとに1回だけ評価)}\\\\')
for r in ('CFS', 'CFS-kNN'): L.append(f'{LABEL[r]}~\\cite{{{CITE[r]}}} & ' + ' & '.join(cell(r, c, True) for c in COLS) + f' & {PASSES[r]} & {sec_(r)}\\\\')
L.append('\\textbf{Ours：\\method} & ' + ' & '.join(cell(None, c, False) for c in COLS) + f' & {NUM["PassX"]}$^{{\\ddagger}}$ & {sec_("BURST")}\\\\\\midrule')
L.append(f"\\multicolumn{{11}}{{@{{}}l}}{{test 画像(残り8つの先行手法. この画像での値は \\method{{}} {NUM['OursT']}, CFS {NUM['DiagT']}, CFS(kNN ヘッド) {NUM['PriorT']})}}\\\\")
for r in OTH: L.append(f'{LABEL[r]}~\\cite{{{CITE[r]}}} & ' + ' & '.join(cell(r, c, True) for c in COLS) + f' & {PASSES[r]} & {sec_(r)}\\\\' + ('\\bottomrule' if r == OTH[-1] else ''))
W['tab_main.tex'] = '\n'.join(L) + '\n'          # the trained rotation classifier (a reference outside the diffusion models) is not shown in this version
w = CDm['rows']['CFS-kNN']['cmp']; num('PriorUpD', str(w[0])); num('PriorSameD', str(w[1])); num('PriorDownD', str(w[2])); assert sum(w) == 51
ob = max(OTH, key=lambda r: T[r]['mean']); num('OtherBestT', rd(T[ob]['mean'])); assert ob == 'MSMA*' and T[ob]['mean'] < T['CFS']['mean'] < T['CFS-kNN']['mean']        # on the test split CFS is the strongest of the ten
assert ODm['mean'] > max(col(r, ('mean', None)) for r in PRIOR) + 8 and ODm['fpr_mean'] < 0.5 * min(col(r, ('fpr_mean', None)) for r in PRIOR)
CPm = J('testd_pairs')
for nm, (t, o) in (('PairCHund', ('edmc10', 'cifar100_test')), ('PairSsb', ('in64', 'in64_ssb_hard')), ('PairNinco', ('in64', 'in64_ninco'))): num(f'{nm}D', rd(CPm[t][o]['o']))
v1n, v1t = DV['res']['none|fz'], DV['res']['e:transp|fz']; num('ValOneGain', f2(v1t['v1'] - v1n['v1'])); assert 0 < v1t['v1'] - v1n['v1'] < 0.5 and v1t['v2'] - v1n['v2'] > 2.5     # on val1 the unit adds little
for i, t in enumerate(TAGS): num(f'ValOneNone{SID[t]}', f2(v1n['id1'][i])); num(f'ValOneTr{SID[t]}', f2(v1t['id1'][i]))
assert v1t['id1'][0] < v1n['id1'][0] and v1t['id1'][1] > v1n['id1'][1] and v1t['id1'][3] > v1n['id1'][3]
num('CfsKnnCelebInD', rd(CPm['in64']['in64_celeba_test']['k'][0])); num('DiffPathSvhnGapT', rd(T['DiffPath']['ids'][1] - O['ids'][1]))
w = T['CFS-kNN']['cmp']; num('PriorUpT', str(w[0])); num('PriorSameT', str(w[1])); num('PriorDownT', str(w[2]))

# ---------------------------------------------------------------- the symmetries of the square: train-only structure and each of them as the unit
ORI = MV2['ori']; ix = ORI.index
JN = {'rot90': '90度回転', 'rot180': '180度回転', 'rot270': '270度回転', 'hflip': '左右反転', 'vflip': '上下反転', 'transp': '転置', 'atransp': '反転置'}
ORD = ['transp', 'rot270', 'atransp', 'rot90', 'rot180', 'vflip', 'hflip']
CLS = {'hflip': '1', 'rot180': '2', 'vflip': '2', 'rot90': '3', 'atransp': '3', 'rot270': '4', 'transp': '4'}                      # the four sets of Figure 4b (cosets of {identity, hflip})
PARTNER = {'rot90': 'atransp', 'atransp': 'rot90', 'rot270': 'transp', 'transp': 'rot270', 'rot180': 'vflip', 'vflip': 'rot180'}; SWAP = ['rot90', 'rot270', 'transp', 'atransp']; KEEP = ['rot180', 'hflip', 'vflip']; NATID = ['edmc10', 'dpceleba', 'in64']
auc_ = lambda t, k: MV2['res'][t]['ori']['auroc'][ix(k)]; gm = lambda t, g, a, b='transp': math.exp(MV2['res'][t][g]['mlog'][ix(a)] - MV2['res'][t][g]['mlog'][ix(b)])
tr = [auc_(t, 'transp') for t in TAGS]; num('AucTrMin', rd(min(tr))); num('AucTrMax', rd(max(tr))); assert min(tr) > 76
for t in TAGS: num(f'AucTr{SID[t]}', rd(auc_(t, 'transp'))); num(f'AucHf{SID[t]}', rd(auc_(t, 'hflip')))
num('AucSwapMin', rd(min(auc_(t, k) for t in TAGS for k in SWAP))); num('AucKeepSvhnMin', rd(min(auc_('l6svhn', k) for k in KEEP))); num('AucKeepSvhnMax', rd(max(auc_('l6svhn', k) for k in KEEP)))
assert all(auc_(t, 'hflip') < 54 for t in NATID) and max(auc_('l6svhn', k) for k in KEEP) < 65
for k in SWAP: assert min(auc_(t, k) for t in TAGS) > 76, k
for k in KEEP: assert min(auc_(t, k) for t in TAGS) < 65, k                       # every other symmetry fails on at least one ID data set
nrow = 0; win = []
for t in NATID:
    for g in 'fz':
        R_ = MV2['res'][t][g]['rho']
        for k, p in PARTNER.items():
            r_ = {o: R_[ix(k)][ix(o)] for o in ORI if o != k}; assert max(r_, key=r_.get) == p, (t, g, k); nrow += 1; win.append(r_[p])
num('RhoRows', str(nrow)); num('RhoInMin', f2(min(win))); num('RhoInMax', f2(max(win)))
sw = [gm(t, g, k) for t in TAGS for g in 'fz' for k in SWAP if k != 'transp']; num('SwapRatioMin', f2(min(sw))); num('SwapRatioMax', f2(max(sw))); assert 0.96 < min(sw) and max(sw) < 1.05, (min(sw), max(sw))
rs = [MV2['res'][t][g]['rho'][ix('transp')][ix(k)] for t in TAGS for g in 'fz' for k in SWAP if k != 'transp']; num('SwapRhoMin', f2(min(rs))); num('SwapRhoMax', f2(max(rs)))
dv = lambda k, c: DV['res'][k + '|fz'][c]; two = lambda k, c: DV['two'][k][c]; TST = {'hflip': 'o:hflip', 'vflip': 'o:vflip', 'rot180': 'o:rot180'}
L = ['% written by gen/mk.py from data/mv2.json (train images), data/devslim.json (val1 | val2, bank of 5,000 train images) and data/sum_tra.json (test)']
for k in ORD:
    b0, b1 = ('\\textbf{', '}') if k == 'transp' else ('', ''); tv = rd(O['mean']) if k == 'transp' else (rd(T[TST[k]]['mean']) if k in TST else '--')
    L.append(f"{b0}{JN[k]}{'(\\method)' if k == 'transp' else ''}{b1} & {CLS[k]} & " + ' & '.join(rd(auc_(t, k)) for t in TAGS) + f" & {b0}{f2(dv('e:' + k, 'v1'))}{b1} & {b0}{f2(dv('e:' + k, 'v2'))}{b1} & ${sg(two('e:' + k, 'zT'), 2)}$ & {b0}{tv}{b1}\\\\" + ('\\addlinespace[1.5pt]' if k in ('rot270', 'rot90', 'vflip') else ''))
L.append('\\midrule')
for lab, kk, tv in (('7つすべて(幾何平均)', 'D4', T['all7']['mean']), ('軸を入れ替える4つ(幾何平均)', 'side', T['o:swap']['mean']), ('3つの回転(幾何平均)', 'rot', T['o:C4']['mean'])):
    L.append(f"\\multicolumn{{7}}{{@{{}}l}}{{{lab}}} & {f2(dv(kk, 'v1'))} & {f2(dv(kk, 'v2'))} & ${sg(two(kk, 'zT'), 2)}$ & {rd(tv)}\\\\")
L.append(f"\\multicolumn{{7}}{{@{{}}l}}{{単位なし(距離のみ)}} & {f2(dv('none', 'v1'))} & {f2(dv('none', 'v2'))} & -- & {rd(T['no orbit']['mean'])}\\\\\\bottomrule"); W['tab_unit.tex'] = '\n'.join(L) + '\n'
n1, n2 = dv('none', 'v1'), dv('none', 'v2')
assert dv('e:hflip', 'v1') < n1 and dv('e:hflip', 'v2') < n2 and all(dv('e:' + k, 'v1') > n1 and dv('e:' + k, 'v2') > n2 for k in SWAP)
assert dv('D4', 'v1') <= dv('e:transp', 'v1') and dv('D4', 'v2') <= dv('e:transp', 'v2') and dv('side', 'v2') <= dv('e:transp', 'v2') + 0.05
for nm, k in (('None', 'none'), ('Tr', 'e:transp'), ('Seven', 'D4'), ('Hf', 'e:hflip'), ('Vf', 'e:vflip'), ('Rot', 'e:rot180'), ('Shuf', 'shuf'), ('Nn', 'nn10'), ('Qswap', 't:qswap'), ('Hshift', 't:hshift'), ('Neg', 't:neg'),
               ('Fonly', None), ('Zonly', None), ('NoD', 'nod'), ('Rone', 'R1'), ('Rten', 'R10'), ('Rhund', 'R100'), ('Rthou', 'R1000'), ('ExpTwoOne', 'exp21'), ('ExpOneTwo', 'exp12'), ('UnitOnly', 'unit only')):
    r = DV['res']['e:transp|f'] if nm == 'Fonly' else (DV['res']['e:transp|z'] if nm == 'Zonly' else DV['res'][k + '|fz']); num(f'Val{nm}One', f2(r['v1'])); num(f'Val{nm}Two', f2(r['v2']))
num('ValNoneFpr', rd(dv('none', 'f2'))); num('ValTrFpr', rd(dv('e:transp', 'f2')))
v1s = [dv('e:' + k, 'v1') for k in SWAP]; v2s = [dv('e:' + k, 'v2') for k in SWAP]; num('ValSwapOneMin', f2(min(v1s))); num('ValSwapOneMax', f2(max(v1s))); num('ValSwapTwoMin', f2(min(v2s))); num('ValSwapTwoMax', f2(max(v2s)))
num('ZtTr', f2(two('e:transp', 'zT'))); num('ZA', f2(two('e:transp', 'zA'))); num('VrTr', f2(two('e:transp', 'vr'))); num('ZtHf', sg(two('e:hflip', 'zT'), 2)); num('ZtShuf', sg(two('shuf', 'zT'), 2)); num('ZtNn', sg(two('nn10', 'zT'), 2)); num('CorrNn', sg(two('nn10', 'corr'), 2)); num('CorrTr', sg(two('e:transp', 'corr'), 2))
bn_gap = max(abs(two(k, 'bnS') - dv(k, 'v2')) for k in DV['two']); num('BnGapMax', rd(math.ceil(bn_gap * 10 - 1e-9) / 10, 1)); assert two('e:transp', 'zS') > two('e:transp', 'zA') and two('shuf', 'zS') < two('shuf', 'zA') and two('e:hflip', 'zS') < two('e:hflip', 'zA')
# controls (val1 | val2)
CTRL = [('\\textbf{転置(\\method)}', 'e:transp', 'o', 'o'), ('4分割の入れ替え', 't:qswap', 'o', 'x'), ('横に半分ずらす', 't:hshift', 'o', 'x'), ('符号の反転', 't:neg', 'x', '--'), ('$2{\\times}2$ の平均', 't:blur', 'x', '--'), ('中央の拡大', 't:zoom', 'x', '--'),
        ('灰色化', 't:grey', 'x', '--'), ('別のノイズ', 't:noise', 'x', '--')]
MK = {'o': '$\\checkmark$', 'x': '$\\times$', '--': '--'}
crow_ = lambda lab, k, a, b: f"{lab} & {MK[a]} & {MK[b]} & {f2(dv(k, 'v1'))} & {f2(dv(k, 'v2'))} & {f2(two(k, 'bnS'))} & ${sg(two(k, 'zT'), 2)}$ & {f2(two(k, 'vr'))}\\\\"
L = ['% written by gen/mk.py from data/devslim.json (val1 | val2; bank of 5,000 train images)'] + [crow_(*c) for c in CTRL] + ['\\midrule', crow_('転置の単位を別の train 画像に', 'shuf', '--', '--'), crow_('10番目の近傍の距離', 'nn10', '--', '--'),
     f"単位なし(距離のみ) & -- & -- & {f2(n1)} & {f2(n2)} & {f2(two('e:transp', 'bnA'))} & -- & 1\\\\\\bottomrule"]
C5 = SM['col5']; assert abs(C5['tr|fz'][1] - dv('e:transp', 'v2')) < 0.006 and abs(C5['none|fz'][1] - n2) < 0.006                    # the colour runs reproduce the reference rows
colrow = lambda lab, k, a: f"{lab} & {MK['x']} & {MK['--']} & {f2(C5[k][0])} & {f2(C5[k][1])} & -- & -- & --\\\\"            # a colour map changes the value of every pixel: not a permutation of the pixels
i_ = L.index('\\midrule'); L[i_:i_] = ['\\addlinespace[1.5pt]', colrow('色：チャネルの巡回', 'gbr|fz', 'o'), colrow('色：チャネルの5通りの入れ替え', 'col|fz', 'o'), colrow('色：色相の180度回転', 'h180|fz', 'x')]
W['tab_ctrl.tex'] = '\n'.join(L) + '\n'
for nm, k in (('ColAll', 'col|fz'), ('ColCyc', 'gbr|fz'), ('ColHue', 'h180|fz'), ('ColF', 'col|f'), ('ColZ', 'col|z')): num(nm + 'One', f2(C5[k][0])); num(nm + 'Two', f2(C5[k][1]))
assert C5['col|fz'][0] < n1 and C5['col|fz'][1] < n2 and C5['col|f'][1] < C5['none|f'][1] - 10 and abs(C5['col|z'][1] - C5['none|z'][1]) < 0.5
nonperm = ['t:blur', 't:zoom', 't:grey', 't:noise']; assert all(dv(k, 'v1') < n1 and dv(k, 'v2') < n2 for k in nonperm) and dv('shuf', 'v1') < n1 and dv('shuf', 'v2') < n2 and dv('nn10', 'v1') < n1 and dv('nn10', 'v2') < n2
assert all(n2 < dv(k, 'v2') < dv('e:transp', 'v2') and dv(k, 'v1') < n1 for k in ['t:qswap', 't:hshift', 't:neg'])
num('ValNonPermTwoMin', f2(min(dv(k, 'v2') for k in nonperm))); num('ValNonPermTwoMax', f2(max(dv(k, 'v2') for k in nonperm)))
# the parts of the score with the transposed unit (val1 | val2)
def prow(lab, r, last=''): return f"{lab} & {f2(r['v1'])} & {f2(r['v2'])} & {rd(r['f2'])} & {rd(r['ud'])}\\\\{last}"
R_ = DV['res']
W['tab_parts.tex'] = '\n'.join(['% written by gen/mk.py from data/devslim.json (val1 | val2; bank of 5,000 train images; five-data-set means)', prow('\\textbf{\\method}', R_['e:transp|fz'], '\\midrule'),
    prow('単位なし(距離のみ)', R_['none|fz']), prow('単位のみ(距離なし)', R_['unit only|fz'], '\\midrule'), prow('割合 $2:1$\\,($\\tau/r^{2}$)', R_['exp21|fz']), prow('割合 $1:2$\\,($\\tau^{2}/r$)', R_['exp12|fz'], '\\midrule'),
    prow('最も近い1枚だけ', R_['R1|fz']), prow('近い10枚の平均', R_['R10|fz']), prow('近い100枚の平均', R_['R100|fz']), prow('近い1000枚の平均', R_['R1000|fz'], '\\midrule'),
    prow('$f$ だけ', R_['e:transp|f']), prow('$z$ だけ', R_['e:transp|z']), prow('$d_g$ を掛けない', R_['nod|fz'], '\\bottomrule')]) + '\n'
assert R_['e:transp|f']['v2'] < R_['e:transp|fz']['v2'] and R_['e:transp|z']['v2'] < R_['e:transp|fz']['v2'] and R_['R1|fz']['v2'] < R_['e:transp|fz']['v2'] and R_['nod|fz']['v2'] < R_['e:transp|fz']['v2']
idg = lambda k, i: DV['res'][k + '|fz']['id2'][i]
for nm, i in (('Cten', 0), ('Svhn', 1), ('In', 3)): g_ = [idg('e:' + k, i) - idg('none', i) for k in SWAP]; assert min(g_) > 1.5; num(f'SymidSwapGain{nm}Min', rd(math.floor(min(g_) * 10 + 1e-6) / 10))
assert all(idg('e:' + k, 2) == idg('none', 2) == 100.0 for k in SWAP); fd_ = [idg('none', 4) - idg('e:' + k, 4) for k in SWAP]; assert 0 < min(fd_) and max(fd_) < 0.2; num('SymidFmDropMin', f2(min(fd_))); num('SymidFmDropMax', f2(max(fd_)))
assert idg('e:vflip', 1) < idg('none', 1) and idg('e:hflip', 1) < idg('none', 1)
assert R_['R100|fz']['v1'] > R_['e:transp|fz']['v1'] and max(R_[k + '|fz']['v2'] for k in ('R1', 'R10', 'R100', 'R1000')) < R_['e:transp|fz']['v2']
assert R_['exp12|fz']['v1'] < R_['e:transp|fz']['v1'] and R_['exp12|fz']['v2'] < R_['e:transp|fz']['v2'] and R_['exp21|fz']['v1'] > R_['e:transp|fz']['v1'] and R_['exp21|fz']['v2'] < R_['e:transp|fz']['v2']
num('GainFonly', f2(R_['e:transp|fz']['v2'] - R_['e:transp|f']['v2'])); num('ValNoneFOne', f2(R_['none|f']['v1'])); num('ValNoneFTwo', f2(R_['none|f']['v2'])); num('ValNoneZOne', f2(R_['none|z']['v1'])); num('ValNoneZTwo', f2(R_['none|z']['v2']))
# full bank on val (addendum K): the transposed unit, no unit, seven copies, the input's own transposed copy (two passes)
F_ = SK
for nm, k in (('FullTr', 'tr'), ('FullNone', 'none'), ('FullSeven', 'seven'), ('Own', 'own')): num(f'Val{nm}One', f2(F_[k]['v1'])); num(f'Val{nm}Two', f2(F_[k]['v2']))
assert F_['own']['v1'] < F_['tr']['v1'] and F_['own']['v2'] < F_['tr']['v2'] and F_['seven']['v2'] < F_['tr']['v2']

# ---------------------------------------------------------------- the output of the trained denoiser (train images)
r25 = lambda t: dict(zip(ORI, EQ['res'][t]['sig']['0.2512']['rel'])); r01 = lambda t: dict(zip(ORI, EQ['res'][t]['sig']['0.01']['rel'])); EQT = [t for t in TAGS if t != 'l6svhn']
assert all(min(r25(t), key=r25(t).get) == 'hflip' for t in EQT) and all(r25(t)['transp'] > 1.25 * r25(t)['hflip'] for t in TAGS)
num('EqTrMin', rd(min(r25(t)['transp'] for t in TAGS), 3)); num('EqTrMax', rd(max(r25(t)['transp'] for t in TAGS), 3)); num('EqHfMin', rd(min(r25(t)['hflip'] for t in EQT), 3)); num('EqHfMax', rd(max(r25(t)['hflip'] for t in EQT), 3))
num('EqTrHfMin', f2(min(r25(t)['transp'] / r25(t)['hflip'] for t in TAGS))); num('EqTrHfMax', f2(max(r25(t)['transp'] / r25(t)['hflip'] for t in TAGS)))
num('EqLowTrHfMin', f2(min(r01(t)['transp'] / r01(t)['hflip'] for t in TAGS))); num('EqLowTrHfMax', f2(max(r01(t)['transp'] / r01(t)['hflip'] for t in TAGS))); assert all(r01(t)['transp'] > r01(t)['hflip'] for t in TAGS)
L = ['% written by gen/mk.py from data/eqsum.json (2,000 train images per ID data set; full precision)']
for k in ORD: L.append(f"{JN[k]} & " + ' & '.join(rd(r25(t)[k], 3) for t in TAGS) + ' & ' + ' & '.join(rd(r01(t)[k], 3) for t in TAGS) + '\\\\' + ('\\addlinespace[1.5pt]' if k in ('rot270', 'rot90', 'vflip') else ''))
W['supp_eq.tex'] = '\n'.join(L) + '\\bottomrule\n'
L = ['% written by gen/mk.py from data/mv2.json and data/devslim.json (val2; bank of 5,000 train images)']
for k in ORD: L.append(f"{JN[k]} & " + ' & '.join(f"{rd(auc_(t, k))} & {f2(DV['res']['e:' + k + '|fz']['id2'][i])}" for i, t in enumerate(TAGS)) + '\\\\' + ('\\addlinespace[1.5pt]' if k in ('rot270', 'rot90', 'vflip') else ''))
L.append('\\midrule'); L.append('単位なし(距離のみ) & ' + ' & '.join(f"-- & {f2(DV['res']['none|fz']['id2'][i])}" for i in range(5)) + '\\\\\\bottomrule'); W['supp_symid.tex'] = '\n'.join(L) + '\n'

# ---------------------------------------------------------------- supplement: configuration, time, test', every pair
MODEL = {'edmc10': ('EDM(VP, DDPM++)~\\cite{karras2022edm}', 34, 'デコーダ $8{\\times}8$'), 'l6svhn': ('VP-SDE~\\cite{kamkari2024geometric}', 13, 'デコーダ $8{\\times}8$'),
         'dpceleba': ('iDDPM~\\cite{nichol2021improved}', 33, 'デコーダ $8{\\times}8$'), 'in64': ('EDM2-XS(条件なし)~\\cite{karras2024edm2}', 37, 'デコーダ $8{\\times}8$'), 'fmnist': ('U-Net(EDMの前処理), 本研究で学習', 29, 'エンコーダ $8{\\times}8$')}
NTR = {'edmc10': '5万', 'l6svhn': '5万', 'dpceleba': '5万', 'in64': '1万', 'fmnist': '5万'}; RES = {'edmc10': '$32{\\times}32$', 'l6svhn': '$32{\\times}32$', 'dpceleba': '$32{\\times}32$', 'in64': '$64{\\times}64$', 'fmnist': '$32{\\times}32$'}
L = ['% written by gen/mk.py']
for t in TAGS:
    m, nb, part = MODEL[t]; u, a, x = S['blocks'][t]; d = S['dims'][t]; assert BLK[t]['iu'] == u and BLK[t]['ix'] == x and len(BLK[t]['lab']) == nb
    L.append(f"{NAME[t]} & {RES[t]} & {m} & {NTR[t]} & {nb} & {u + 1}({part}) & {rd(auc_(t, 'transp'))} & {x + 1} & {rd(d['f'])} & {rd(d['z'])}\\\\" + ('\\bottomrule' if t == TAGS[-1] else ''))
W['supp_models.tex'] = '\n'.join(L) + '\n'
BR = J('blkrule')                                                                         # full-precision record of the block rule with the transposition alone (data/blkrule.json)
for t in TAGS: assert BR[t]['iu'] == BLK[t]['iu'] and rd(BR[t]['tr_iu']) == rd(BLK[t]['tr'][BLK[t]['iu']]) and rd(BR[t]['tr_max']) == rd(max(BLK[t]['tr'])), t
same_u = [t for t in TAGS if BR[t]['tr_argmax'] == BR[t]['iu']]; num('NSameU', str(len(same_u))); assert [t for t in TAGS if t not in same_u] == ['dpceleba'] and abs(BR['dpceleba']['tr_argmax'] - BR['dpceleba']['iu']) == 1
num('CelebTrAtU', rd(BR['dpceleba']['tr_iu'], 2)); num('CelebTrBest', rd(BR['dpceleba']['tr_max'], 2))
L = ['% written by gen/mk.py: GPU, batch 128, ms per image']
for t in TAGS:
    b = B[t]; L.append(f"{NAME[t]} & {rd(b['full'], 2)} & {rd(b['to_X'], 2)} & {rd(b['f'], 3)} & {rd(b['z'], 3)} & {rd(b['ours_X'], 2)} & {rd(PASS[t]['X'], 2)} & {rd(b['ours_X'] / b['full'], 2)}\\\\" + ('\\bottomrule' if t == TAGS[-1] else ''))
W['supp_time.tex'] = '\n'.join(L) + '\n'
def trow(R, o, lab, r, last=''):
    x = o if r is None else R[r]; g = lambda f: ('--' if x[f] is None else rd(x[f])); return f"{lab} & {g('mean')} & {g('vflip_mean')} & {g('hflip_mean')} & {g('fpr_mean')} & {'--' if r is None else '/'.join(str(v) for v in x['wtl'])}\\\\{last}"
ROWSC = [('\\textbf{\\method}', None, '\\midrule'), ('単位なし(距離のみ)', 'no orbit', ''), ('単位：10番目の近傍の距離', 'nn10', ''), ('単位：近傍の平均距離($w_k$)', 'nnh', '\\midrule'), ('単位：左右反転', 'o:hflip', ''), ('単位：上下反転', 'o:vflip', ''), ('単位：180度回転', 'o:rot180', ''),
         ('単位：軸を入れ替える4つ', 'o:swap', ''), ('単位：3つの回転', 'o:C4', ''), ('単位：4つの鏡映', 'o:flips', ''), ('単位：7つすべて', 'all7', '\\midrule'), ('CFS(kNN ヘッド)~\\cite{rouzoumka2026cfs}', 'CFS-kNN', ''), ('CFS(対角ガウス)~\\cite{rouzoumka2026cfs}', 'CFS', ''), ('参考(学習あり)', 'A trained', '\\bottomrule')]
def trow2(lab, r, last=''):
    out = []
    for R, o in ((T, O), (TC, OC)):
        x = o if r is None else R[r]; out += [rd(x['mean']), rd(x['vflip_mean']), rd(x['hflip_mean']), rd(x['fpr_mean']), '--' if r is None else '/'.join(str(v) for v in x['wtl'])]
    return f"{lab} & " + ' & '.join(out[:5]) + ' & & ' + ' & '.join(out[5:]) + f'\\\\{last}'
W['supp_test2.tex'] = '\n'.join(["% written by gen/mk.py: rows scored on test and on test' (five-data-set means)"] + [trow2(*r) for r in ROWSC]) + '\n'

# ---------------------------------------------------------------- the confirmation split (data/testd*.json): BURST, the same without the unit, and the two heads of CFS
CD = J('testd'); CP = J('testd_pairs'); CS = J('testd_sets')['data']; OD = CD['BURST']; assert CD['n_pairs'] == 51 and CD['seeds'] == [0, 1, 2] and max(max(v) for v in CD['code_path_check'].values()) == 0
for t in TAGS: assert set(CP[t]) == set(P[t]), t
num('OursD', rd(OD['mean'])); num('OursLoD', rd(OD['ci'][0])); num('OursHiD', rd(OD['ci'][1])); num('UdD', rd(OD['vflip_mean'])); num('HfD', rd(OD['hflip_mean'])); num('FprD', rd(OD['fpr_mean']))
for nm, r in (('Prior', 'CFS-kNN'), ('Diag', 'CFS'), ('NoUnit', 'no unit')):
    x = CD['rows'][r]; num(f'{nm}D', rd(x['mean'])); num(f'{nm}UdD', rd(x['vflip_mean'])); num(f'{nm}FprD', rd(x['fpr_mean'])); num(f'Gap{nm}D', rd(x['d5'][0])); num(f'Gap{nm}LoD', rd(x['d5'][1])); num(f'Gap{nm}HiD', rd(x['d5'][2]))
    w = x['wtl']; num(f'{nm}WinD', str(w[0])); num(f'{nm}TieD', str(w[1])); num(f'{nm}LossD', str(w[2])); assert sum(w) == 51 and x['d5'][1] > 0 and x['mean'] < OD['mean'], r     # the interval of every difference excludes zero
assert CD['rows']['CFS-kNN']['wtl'][2] == 0 and CD['rows']['no unit']['wtl'][2] == 0 and abs(OD['mean'] - O['mean']) <= 0.15 and OD['fpr_mean'] < 0.5 * CD['rows']['CFS-kNN']['fpr_mean']
for i, t in enumerate(TAGS): num(f'Ours{SID[t]}D', rd(OD['ids'][i]))
num('ConfFiles', str(len(CS))); num('ConfImages', f"{sum(v['n'] for v in CS.values()):,}".replace(',', '{,}')); REU = {n: v['reused'] for n, v in CS.items() if v['reused']}; num('ConfReuseChund', str(REU['cifar100_test']))
assert all(v['n'] == 500 for v in CS.values()) and REU == {'cifar10_test': 500, 'textures': 500, 'synth_noise': 500, 'synth_const': 500, 'g32_synth_noise': 500, 'g32_synth_const': 500, 'cifar100_test': REU['cifar100_test']}
FRESH = {t: [o for o in NAT[t] if o not in REU] for t in TAGS if IDD[t] not in REU}; assert list(FRESH) == ['l6svhn', 'dpceleba', 'in64', 'fmnist'] and [len(v) for v in FRESH.values()] == [6, 6, 7, 4]   # natural pairs with no reused image
num('ConfFreshPairs', str(sum(len(v) for v in FRESH.values())))
for nm, j in (('Ours', 0), ('NoUnit', 1), ('Prior', 3)): num(f'ConfFresh{nm}', rd(mean([mean([CP[t][o]['full'][j] for o in FRESH[t]]) for t in FRESH])))
assert float(NUM['ConfFreshOurs']) > float(NUM['ConfFreshNoUnit']) > float(NUM['ConfFreshPrior'])
rest = mean([T['A trained']['ids'][i] - O['ids'][i] for i in (0, 1, 2, 4)]); assert rest > 0 and O['ids'][3] - T['A trained']['ids'][3] > 5 and T['A trained']['vflip_mean'] > O['vflip_mean']; num('TrainedRestGap', rd(rest))   # the higher mean of BURST comes from ImageNet-64 alone
def crow(lab, x, first, last=''):
    base = f'{lab} & ' + ' & '.join(rd(v) for v in x['ids']) + f" & {rd(x['mean'])} & {rd(x['vflip_mean'])} & {rd(x['fpr_mean'])}"
    return base + (' & -- & --' if first else f" & {rd(x['d5'][0])}({rd(x['d5'][1])}--{rd(x['d5'][2])}) & {'/'.join(str(v) for v in x['wtl'])}") + f'\\\\{last}'
L = ['% written by gen/mk.py: the confirmation split (evaluated once) and the same rows on the test split']
L += ['\\multicolumn{11}{@{}l}{確認用の画像(手法を固定したあとに引き, 1回だけ評価)}\\\\', crow('\\textbf{\\method}', OD, True), crow('単位なし(距離のみ)', CD['rows']['no unit'], False),
      crow('CFS(kNN ヘッド)', CD['rows']['CFS-kNN'], False), crow('CFS(対角ガウス)', CD['rows']['CFS'], False, '\\midrule')]
L += ['\\multicolumn{11}{@{}l}{test 画像(表~\\ref{tab:test}と同じ行)}\\\\', crow('\\textbf{\\method}', O, True), crow('単位なし(距離のみ)', T['no orbit'], False),
      crow('CFS(kNN ヘッド)', T['CFS-kNN'], False), crow('CFS(対角ガウス)', T['CFS'], False, '\\bottomrule')]
W['supp_confirm.tex'] = '\n'.join(L) + '\n'

def cc(x, v): return ('\\cellcolor{firstblue}' if v in ('w', 'h') else ('\\cellcolor{lossred}' if v in ('l', 'x') else '')) + rd(x)
L = ['% written by gen/mk.py']
for t in TAGS:
    order = NAT[t] + [k for k in P[t] if 'synth' in k] + [IDD[t] + '__vflip', '__hflip']
    for j, o in enumerate(order):
        e = P[t][o]; name = '上下反転' if o.endswith('__vflip') else ('左右反転$^{\\S}$' if o == '__hflip' else SETN[o])
        cells = [rd(e['o']), cc(*e['n']), cc(*e['k']), (cc(e['b'][0], e['b'][2]) + f"\\,{{\\tiny {SHORT[e['b'][1]]}}}") if 'b' in e else '--']
        c = CP[t][o]; cells += [rd(c['o']), cc(*c['n']), cc(*c['k'])]                      # the same pair on the confirmation split
        L.append((f'\\multirow{{{len(order)}}}{{*}}{{{NAME[t]}}}' if j == 0 else '') + f' & {name} & ' + ' & '.join(cells) + '\\\\')
    L.append('\\bottomrule' if t == TAGS[-1] else '\\midrule')
W['supp_pairs_t.tex'] = '\n'.join(L) + '\n'

# ---------------------------------------------------------------- Figure: score histograms without / with the unit (stored test scores, noise seed 0; two bins merged: width 0.5)
def steps(h):
    lo, hi, n = FD['hist'][h]['edges']; w = (hi - lo) / n; out = {}
    for key in ('id', 'ood'):
        v = FD['hist'][h][key]; out[key] = [(lo + 2 * w * j, (v[2 * j] + v[2 * j + 1]) / 2) for j in range(n // 2)]
    keep = [j for j in range(n // 2) if out['id'][j][1] > 0 or out['ood'][j][1] > 0]; a_, b_ = max(min(keep) - 1, 0), min(max(keep) + 2, n // 2)
    st = lambda p: ' '.join(f'({x:.2f},{y:.4f})' for x, y in p[a_:b_]) + f' ({p[b_ - 1][0] + 2 * w:.2f},0)'
    return st(out['id']), st(out['ood']), FD['hist'][h]['auroc']
def hist_fig(tag, width, height, legname):
    L = ['% written by gen/mk.py from data/fig_tra.json (stored test scores, noise seed 0)', '\\begin{tikzpicture}', f'\\begin{{groupplot}}[group style={{group size=2 by 1, horizontal sep=7mm}}, width={width}, height={height},',
         '  tick label style={font=\\figlab}, label style={font=\\figlab}, title style={font=\\figlab, yshift=-1.6mm, align=center}, xlabel={標準化したスコア},',
         '  legend style={font=\\figlab, draw=none, fill=none, legend columns=2, /tikz/every even column/.append style={column sep=3mm}}]']
    for j, (k, ttl) in enumerate(((f'{tag}|logr', '距離のみ'), (f'{tag}|tra', '\\method'))):
        a_, b_, au = steps(k); L.append(f"\\nextgroupplot[title={{{ttl}\\\\AUROC {rd(au)}\\%}}" + (f', ylabel={{密度}}, legend to name={legname}' if j == 0 else '') + ']')
        L.append(f'\\addplot[const plot, navyc, line width=0.7pt] coordinates {{{a_}}};'); L.append(f'\\addplot[const plot, redc, densely dashed, line width=0.7pt] coordinates {{{b_}}};')
        if j == 0: L.append('\\legend{分布内の画像, 分布外の画像}')
    return '\n'.join(L + ['\\end{groupplot}', '\\end{tikzpicture}\\\\[-0.5mm]', f'\\pgfplotslegendfromname{{{legname}}}']) + '\n'
W['figs/fig_hist_in64.tex'] = hist_fig('in64', '38mm', '33mm', 'histlegA'); W['figs/fig_hist_c10.tex'] = hist_fig('edmc10', '56mm', '42mm', 'histlegB')
for nm, k in (('HistInDist', 'in64|logr'), ('HistInOurs', 'in64|tra'), ('HistCtenDist', 'edmc10|logr'), ('HistCtenOurs', 'edmc10|tra')): num(nm, rd(FD['hist'][k]['auroc']))

# ---------------------------------------------------------------- Figure: every pair, Ours against CFS (kNN head) and against the best of the ten prior methods (test)
MARK = {'edmc10': ('*', 'navyc'), 'l6svhn': ('square*', 'redc'), 'dpceleba': ('triangle*', 'black'), 'in64': ('diamond*', 'navyc!55'), 'fmnist': ('pentagon*', 'black!45')}
L = ['% written by gen/mk.py from data/sum_tra_pairs2.json (the 51 pairs of the test images; AUROC, %)', '\\begin{tikzpicture}',
     '\\begin{groupplot}[group style={group size=2 by 1, horizontal sep=10mm}, width=45mm, height=45mm, tick label style={font=\\figlab}, label style={font=\\figlab}, title style={font=\\figlab, yshift=-1.6mm},',
     '  legend style={font=\\figlab, draw=none, fill=none, legend columns=5, /tikz/every even column/.append style={column sep=1.5mm}}]']
for j, (col_, ttl, xl) in enumerate((('k', '(a) CFS の kNN ヘッドとの比較', 'CFS(kNN ヘッド)'), ('b', '(b) 10手法の組ごとの最良との比較', '10手法の最良'))):
    allv = [v for t in TAGS for o, e in P[t].items() if o != '__hflip' for v in (e['o'], e[col_][0])]; lo_, hi_ = min(allv), max(allv)
    L.append(f"\\nextgroupplot[title={{{ttl}}}, xlabel={{{xl}}}" + (', ylabel={\\method}, legend to name=pairleg' if j == 0 else '') + ']')
    L.append(f'\\addplot[black!45, line width=0.4pt, forget plot] coordinates {{({lo_},{lo_}) ({hi_},{hi_})}};')
    for t in TAGS:
        mk_, c_ = MARK[t]; pts_ = ' '.join(f"({e[col_][0]},{e['o']})" for o, e in P[t].items() if o != '__hflip')
        L.append(f'\\addplot[only marks, mark={mk_}, mark size=1.15pt, {c_}] coordinates {{{pts_}}};')
    if j == 0: L.append('\\legend{' + ', '.join(NAME[t] for t in TAGS) + '}')
L += ['\\end{groupplot}', '\\end{tikzpicture}\\\\[-0.5mm]', '\\pgfplotslegendfromname{pairleg}']; W['figs/fig_pairs.tex'] = '\n'.join(L) + '\n'

# ---------------------------------------------------------------- Figure: per block, how well the copies under three symmetries are told from the upright train images (train images only)
L = ['% written by gen/mk.py from data/blkslim.json (5,000 train images per ID data set, noise seed 0; maximum over the neighbour rank R)', '\\begin{tikzpicture}',
     '\\begin{groupplot}[group style={group size=5 by 1, horizontal sep=7.5mm}, width=41mm, height=33mm, tick label style={font=\\figlab}, title style={font=\\scriptsize, yshift=-1.5mm, text height=1.6ex, text depth=0.3ex},',
     '  xlabel style={font=\\figlab}, ylabel style={font=\\figlab}, xlabel={ブロック(入力側 $\\rightarrow$ 出力側)}, every axis plot/.append style={line width=0.7pt},',
     '  legend style={font=\\figlab, draw=none, fill=none, legend columns=3, /tikz/every even column/.append style={column sep=3mm}}]']
cs = lambda v: ' '.join(f'({i + 1},{x})' for i, x in enumerate(v))
for j, t in enumerate(TAGS):
    b = BLK[t]; L.append(f"\\nextgroupplot[title={{{NAME[t]}}}" + (', ylabel={見分けやすさ(AUROC, \\%)}, legend to name=blkleg' if j == 0 else '') + ']')
    L.append(f"\\draw[black!55, densely dotted, line width=0.6pt] (axis cs:{b['iu'] + 1},\\pgfkeysvalueof{{/pgfplots/ymin}}) -- (axis cs:{b['iu'] + 1},\\pgfkeysvalueof{{/pgfplots/ymax}}) node[pos=0.08, right, inner sep=1pt, font=\\figlab, text=black!75] {{U}};")
    L.append(f"\\addplot[navyc] coordinates {{{cs(b['tr'])}}};"); L.append(f"\\addplot[black, densely dashed] coordinates {{{cs(b['r2'])}}};"); L.append(f"\\addplot[redc] coordinates {{{cs(b['hf'])}}};")
    if j == 0: L.append('\\legend{転置, 180度回転, 左右反転}')
L += ['\\end{groupplot}', '\\end{tikzpicture}\\\\[-0.5mm]', '\\pgfplotslegendfromname{blkleg}']; W['figs/fig_blk.tex'] = '\n'.join(L) + '\n'

# ---------------------------------------------------------------- Figure (supplement): rank correlation between the log displacements of every two symmetries (mean of the three natural-image IDs)
ORD2 = ['hflip', 'rot180', 'vflip', 'rot90', 'atransp', 'rot270', 'transp']
L = ['% written by gen/mk.py from data/mv2.json (train images; mean over CIFAR-10, CelebA and ImageNet-64 of the Spearman correlation)', '\\begin{tikzpicture}[x=6.3mm, y=6.3mm, font=\\figlab]']
for p, g in enumerate('fz'):
    x0 = p * 9.6; M_ = [[sum(MV2['res'][t][g]['rho'][ix(a)][ix(b)] for t in NATID) / 3 for b in ORD2] for a in ORD2]; L.append(f"\\node[anchor=north, font=\\scriptsize] at ({x0 + 3.5},-0.25) {{記述子 ${g}$}};")
    for i, a in enumerate(ORD2):
        L.append(f"\\node[anchor=east] at ({x0 - 0.05},{6.5 - i}) {{{JN[a]}}};"); L.append(f"\\node[anchor=south west, rotate=45, inner sep=1pt] at ({x0 + i + 0.35},7.05) {{{JN[a]}}};")
        for j2, b in enumerate(ORD2):
            v = M_[i][j2]; sh = int(round(100 * max(0.0, min(1.0, v)))); L.append(f"\\fill[navyc!{sh}] ({x0 + j2},{6 - i}) rectangle ({x0 + j2 + 1},{7 - i}); \\node[text={'white' if sh > 55 else 'black'}] at ({x0 + j2 + 0.5},{6.5 - i}) {{{'1' if a == b else '$' + sg(v, 2).lstrip('+') + '$'}}};")
    L.append(f"\\draw[black!60, line width=0.3pt] ({x0},0) rectangle ({x0 + 7},7);")
    for c0, c1 in ((1, 3), (3, 5), (5, 7)): L.append(f"\\draw[redc, line width=0.9pt] ({x0 + c0},{7 - c1}) rectangle ({x0 + c1},{7 - c0});")
W['figs/fig_rho.tex'] = '\n'.join(L + ['\\end{tikzpicture}']) + '\n'

# ---------------------------------------------------------------- Figure: (a) the eight symmetries by coset, the transposition marked; lowest train-only AUROC over the five ID data sets.  (b), (c): static schematics
CMX = {'id': '1,0,0,1', 'hflip': '-1,0,0,1', 'rot180': '-1,0,0,-1', 'vflip': '1,0,0,-1', 'rot90': '0,1,-1,0', 'atransp': '0,1,1,0', 'rot270': '0,-1,1,0', 'transp': '0,-1,-1,0'}      # (x, y) -> (a x + c y, b x + d y), y upwards
JN2 = dict(JN, id='そのまま'); GRP = [(['id', 'hflip'], '分布内にとどまる', 'black!70'), (['rot180', 'vflip'], '上下が逆', 'black!70'), (['rot90', 'atransp'], '横倒し', 'navyc'), (['rot270', 'transp'], '横倒し', 'navyc')]
L = ['% written by gen/mk.py: (a) the eight symmetries of the square by coset of {identity, hflip}; numbers: data/mv2.json (lowest of the five ID data sets, train images).  (b), (c): schematics.',
     '\\begin{tikzpicture}[x=1mm, y=1mm, font=\\figlab, line cap=round, line join=round, >={Stealth[length=1.6mm, width=1.3mm]}]',
     '\\node[anchor=south west, font=\\scriptsize, inner sep=0pt] at (-1,22.5) {\\textbf{(a)}\\ 正方形の8つの対称変換の中の転置};']
x = 5.0
for els, ttl, col in GRP:
    xa = x
    for k in els:
        L.append(f'\\begin{{scope}}[shift={{({x},9)}}]\\draw[{"redc, line width=0.9pt" if k == "transp" else "black!45, line width=0.4pt"}] (-4.3,-4.3) rectangle (4.3,4.3);\\begin{{scope}}[cm={{{CMX[k]},(0,0)}}]'
                 '\\draw[black, line width=0.9pt] (-3.4,-3.1) -- (3.4,-3.1);\\draw[black, line width=0.7pt] (-1.2,-3.1) -- (-1.2,3.1);\\fill[redc] (-1.2,3.1) -- (2.5,2.0) -- (-1.2,0.9) -- cycle;\\end{scope}\\end{scope}')
        L.append(f"\\node[anchor=north, inner sep=1pt{', text=redc' if k == 'transp' else ''}] at ({x},4.1) {{{JN2[k]}}};")
        L.append(f"\\node[anchor=north, inner sep=1pt] at ({x},0.6) {{{'--' if k == 'id' else rd(min(auc_(t, k) for t in TAGS))}}};"); x += 10.2
    L.append(f'\\draw[{col}, line width=0.5pt] ({xa - 4.3},15.6) -- ({xa - 4.3},16.6) -- ({x - 10.2 + 4.3},16.6) -- ({x - 10.2 + 4.3},15.6);'); L.append(f'\\node[anchor=south, text={col}, inner sep=1.2pt] at ({(xa + x - 10.2) / 2},16.6) {{{ttl}}};'); x += 2.6
L.append('\\node[anchor=north west, inner sep=1pt, align=left, text width=88mm] at (-1,-3.2) {下の数：その変換をした train 画像を正立の train 画像と見分ける AUROC(\\%)の, 5つの分布内での最小. 横倒しにする4つだけが, どの分布内でも見分けられる.};')
xb = x + 2.5
L += [f'\\begin{{scope}}[shift={{({xb},0)}}]', '\\node[anchor=south west, font=\\scriptsize, inner sep=0pt] at (-1,22.5) {\\textbf{(b)}\\ 記述子の2つの成分};',
      '\\coordinate (G) at (4,3); \\coordinate (GT) at (30,15); \\coordinate (E) at (17,9);',
      '\\draw[black!55, line width=0.5pt] (G) -- (GT); \\draw[->, navyc, line width=0.9pt] (E) -- (G); \\fill[navyc] (G) circle (0.75); \\draw[navyc, fill=white, line width=0.6pt] ($(GT)+(-0.7,-0.7)$) rectangle ++(1.4,1.4); \\fill[black] (E) circle (0.5);',
      '\\node[anchor=north, text=navyc, inner sep=2pt] at ($(G)+(0,-0.6)$) {$g(x)$}; \\node[anchor=south, text=navyc, inner sep=2pt] at ($(GT)+(0,0.8)$) {$g(\\Tm x)$}; \\node[anchor=south east, inner sep=1.5pt] at ($(E)+(0.2,0.5)$) {$e(x)$};',
      '\\node[anchor=north west, text=navyc, inner sep=1pt] at ($(G)!0.5!(E)+(0.4,-0.6)$) {$o(x)$};',
      '\\draw[black, line width=0.4pt, |<->|] ($(G)+(-2.2,4.77)$) -- node[above, sloped, inner sep=1.5pt] {$\\tau=2|o(x)|$} ($(GT)+(-2.2,4.77)$);',
      '\\node[anchor=north west, inner sep=1pt, align=left, text width=36mm] at (-1,-3.2) {$e$：転置で変わらない成分.\\\\$o$：転置で符号が変わる成分.};', '\\end{scope}']
xc = xb + 41
L += [f'\\begin{{scope}}[shift={{({xc},0)}}]', '\\node[anchor=south west, font=\\scriptsize, inner sep=0pt] at (-1,22.5) {\\textbf{(c)}\\ 定理1：ずれは対数密度の勾配の差};',
      '\\foreach \\a/\\b in {8/5, 5.2/3.2, 2.5/1.5}{\\draw[navyc, line width=0.5pt, rotate around={20:(7.5,1.5)}] (7.5,1.5) ellipse (\\a mm and \\b mm);}',
      '\\foreach \\a/\\b in {8/5, 5.2/3.2, 2.5/1.5}{\\draw[redc, densely dashed, line width=0.5pt, rotate around={70:(33,1.5)}] (33,1.5) ellipse (\\a mm and \\b mm);}',
      '\\node[text=navyc, anchor=north, inner sep=1pt] at (7.5,-4.6) {正立の分布}; \\node[text=redc, anchor=north, inner sep=1pt] at (33,-6.9) {転置した分布};',
      '\\coordinate (Y) at (20,20.4); \\coordinate (A) at (14.6,13.2); \\coordinate (Bq) at (25.4,13.2);',
      '\\draw[->, navyc, line width=0.8pt] (Y) -- (A); \\draw[->, redc, line width=0.8pt] (Y) -- (Bq); \\draw[->, black, line width=1.0pt] (A) -- (Bq); \\fill[black] (Y) circle (0.6);',
      '\\node[anchor=west, inner sep=2pt] at ($(Y)+(0.6,0.4)$) {入力 $y$}; \\node[anchor=east, text=navyc, inner sep=1.5pt] at ($(A)+(-0.6,0)$) {$D(y)$}; \\node[anchor=west, text=redc, inner sep=1.5pt] at ($(Bq)+(0.6,0)$) {$\\Tm D(\\Tm y)$};',
      '\\node[anchor=north, inner sep=2pt] at (20,12.6) {ずれ $\\Delta(y)$};', '\\end{scope}', '\\end{tikzpicture}']
W['figs/fig_sym.tex'] = '\n'.join(L) + '\n'

VS = ['s002', 's005', 's010', 's020', 's050']; L = ['% written by gen/mk.py from data/summary_m.json (val2 AUROC per noise level; below: transposed copies told apart, train images only)']
for t in TAGS:
    r = SM['sig'][t]; bv = max(VS, key=lambda v: r[v][1]) if max(r[v][1] for v in VS) - min(r[v][1] for v in VS) > 0.02 else None; L.append(f'{NAME[t]} & ' + ' & '.join((f'\\textbf{{{f2(r[v][1])}}}' if v == bv else f2(r[v][1])) for v in VS) + '\\\\')
L.append('\\midrule'); L.append('5つの平均 val1 & ' + ' & '.join(f2(SM['sig5'][v][0]) for v in VS) + '\\\\'); L.append('5つの平均 val2 & ' + ' & '.join((f'\\textbf{{{f2(SM["sig5"][v][1])}}}' if v == 's010' else f2(SM['sig5'][v][1])) for v in VS) + '\\\\\\midrule')
L.append('\\multicolumn{6}{@{}l}{\\textit{転置した train 画像の見分けやすさ}}\\\\')
for t in TAGS: L.append(f'{NAME[t]} & ' + ' & '.join(rd(SM['sig'][t][v][3]) for v in VS) + '\\\\' + ('\\bottomrule' if t == TAGS[-1] else ''))
W['supp_sig.tex'] = '\n'.join(L) + '\n'; assert max(VS, key=lambda v: SM['sig5'][v][1]) == 's010' and all(SM['sig'][t]['s050'][3] >= SM['sig'][t]['s002'][3] for t in TAGS) and abs(SM['sig5']['s010'][1] - dv('e:transp', 'v2')) < 0.006
PQ = SM['pairs']['in64']; num('SsbLo', rd(PQ['in64_ssb_hard'][0])); num('SsbRef', rd(PQ['in64_ssb_hard'][2])); num('SsbHi', rd(PQ['in64_ssb_hard'][4])); num('InatLo', rd(PQ['in64_inaturalist'][0])); num('InatRef', rd(PQ['in64_inaturalist'][2])); num('InatHi', rd(PQ['in64_inaturalist'][4]))
# colour units per ID data set (data/col_ids.json): they reproduce the five-data-set means of summary_m.json; the unit is void on the single-channel FashionMNIST
CI = J('col_ids')
for k in ('none|fz', 'tr|fz', 'gbr|fz', 'col|fz', 'h180|fz', 'none|f', 'col|f', 'none|z', 'col|z'):
    for i in (0, 1): assert abs(sum(CI[t][k][i] for t in TAGS) / 5 - C5[k][i]) < 0.006, k
for t in ('edmc10', 'l6svhn', 'in64'):
    for k in ('gbr|fz', 'col|fz', 'h180|fz'): assert CI[t][k][0] < CI[t]['none|fz'][0] and CI[t][k][1] < CI[t]['none|fz'][1], (t, k)
    assert CI[t]['col|f'][0] < CI[t]['none|f'][0] and CI[t]['col|f'][1] < CI[t]['none|f'][1], t
for k in ('gbr|fz', 'col|fz', 'h180|fz'): assert CI['fmnist'][k] == CI['fmnist']['none|fz'] and abs(CI['dpceleba'][k][1] - CI['dpceleba']['none|fz'][1]) < 0.01, k
assert CI['in64']['col|z'][1] > CI['in64']['none|z'][1] and CI['edmc10']['col|z'][1] < CI['edmc10']['none|z'][1] and CI['l6svhn']['col|z'][1] < CI['l6svhn']['none|z'][1]     # the effect on z is mixed
assert CI['edmc10']['tr|fz'][0] < CI['edmc10']['none|fz'][0] and all(CI[t]['tr|fz'][1] > CI[t]['none|fz'][1] - 0.02 for t in TAGS)                                                      # val1 of CIFAR-10 is the one case where the transposed unit is below no unit
L = ['% written by gen/mk.py from data/col_ids.json (val1 | val2 per ID data set; bank of 5,000 train images, noise seed 0)']
for lab, k in (('単位なし(距離だけ)', 'none|fz'), ('転置(\\method)', 'tr|fz'), ('色：チャネルを1つずらす', 'gbr|fz'), ('色：チャネルの入れ替え5通り', 'col|fz'), ('色：色相を$180^{\\circ}$回す', 'h180|fz')):
    L.append(f'{lab} & ' + ' & '.join(f'{f2(CI[t][k][0])} & {f2(CI[t][k][1])}' for t in TAGS) + '\\\\' + ('\\midrule' if k == 'tr|fz' else ''))
W['supp_col.tex'] = '\n'.join(L) + '\\bottomrule\n'
# ---------------------------------------------------------------- numbers under the eight symmetries of Figure 4b: lowest train-only discriminability over the five ID data sets
for nm, k in (('Hflip', 'hflip'), ('Vflip', 'vflip'), ('RotA', 'rot90'), ('RotB', 'rot180'), ('RotC', 'rot270'), ('Transp', 'transp'), ('Atransp', 'atransp')): num(f'SymMin{nm}', rd(min(auc_(t, k) for t in TAGS)))
assert all(float(NUM[f'SymMin{k}']) > 76 for k in ('RotA', 'RotC', 'Transp', 'Atransp')) and all(float(NUM[f'SymMin{k}']) < 65 for k in ('Hflip', 'Vflip', 'RotB'))

# ---------------------------------------------------------------- supplement: every pair.  (1) confirmation split: AUROC and FPR95 of the four rows evaluated there
L = ['% written by gen/mk.py from data/testd_pairs.json (the confirmation split; mean of three noise seeds)']
for t in TAGS:
    order = NAT[t] + [k for k in CP[t] if 'synth' in k] + [IDD[t] + '__vflip', '__hflip']; assert set(order) == set(CP[t]), t
    for j, o in enumerate(order):
        c = CP[t][o]; name = '上下反転' if o.endswith('__vflip') else ('左右反転$^{\\S}$' if o == '__hflip' else SETN[o]); assert rd(c['full'][0]) == rd(c['o']) and [rd(c['full'][i]) for i in (1, 2, 3)] == [rd(c[k][0]) for k in 'nck'], (t, o)
        cells = [f"\\textbf{{{rd(c['o'])}}}", cc(*c['n']), cc(*c['c']), cc(*c['k'])] + [rd(v) for v in c['fpr']]
        L.append((f'\\multirow{{{len(order)}}}{{*}}{{{NAME[t]}}}' if j == 0 else '') + f' & {name} & ' + ' & '.join(cells[:4]) + ' & & ' + ' & '.join(cells[4:]) + '\\\\')
    L.append('\\bottomrule' if t == TAGS[-1] else '\\midrule')
W['supp_pairs_conf.tex'] = '\n'.join(L) + '\n'
for i, r in ((0, None), (1, 'no unit'), (2, 'CFS'), (3, 'CFS-kNN')):                                  # the per-pair values reproduce the rows of the main table
    ids = [mean([CP[t][o]['full'][i] for o in NAT[t]]) for t in TAGS]; x = OD if r is None else CD['rows'][r]; fp = mean([mean([CP[t][o]['fpr'][i] for o in NAT[t]]) for t in TAGS])
    assert [rd(v) for v in ids] == [rd(v) for v in x['ids']] and rd(mean(ids)) == rd(x['mean']) and abs(fp - x['fpr_mean']) < 0.06, (r, ids, x['ids'], fp, x['fpr_mean'])
# (2) test split: BURST, the score without the unit, the ten prior methods and the trained configuration (AUROC and FPR95)
PQ2 = J('prior_pairs_test'); CQ2 = J('cfs_pairs_test'); UQ2 = J('burst_pairs_test'); assert PQ2['split'] == CQ2['split'] == UQ2['split'] == 'test2'
def pv(t, o, m, q='auroc'):                                                                               # CFS: the re-run with per-image scores (the rows of the paper); the other eight and the trained configuration: stored values
    return UQ2[q][t][o][m] if m in ('BURST', 'no unit') else (CQ2[q][t][o][m] if m in ('CFS', 'CFS-kNN') else PQ2[q][t][o][m])
COLS = ['BURST', 'no unit'] + PRIOR + ['A trained']; nloss = {m: 0 for m in PRIOR + ['A trained']}; nwin = dict(nloss); losspairs = set()
LA = ['% written by gen/mk.py from data/burst_pairs_test.json, data/prior_pairs_test.json and data/cfs_pairs_test.json (the test split): AUROC']; LF = [LA[0].replace('AUROC', 'FPR95')]
for t in TAGS:
    order = NAT[t] + [k for k in P[t] if 'synth' in k] + [IDD[t] + '__vflip']; assert set(order) == set(PQ2['auroc'][t]) == set(k for k in P[t] if k != '__hflip'), t
    for j, o in enumerate(order):
        e = P[t][o]; name = '上下反転' if o.endswith('__vflip') else SETN[o]; ours = pv(t, o, 'BURST'); best = max(float(rd(pv(t, o, m))) for m in PRIOR); top = max(best, float(rd(ours)))
        assert rd(ours) == rd(e['o']) and rd(pv(t, o, 'no unit')) == rd(e['n'][0]) and rd(pv(t, o, 'CFS-kNN')) == rd(e['k'][0]) and rd(pv(t, o, 'A trained')) == rd(e['a'][0]) and rd(best) == rd(e['b'][0]), (t, o)
        cells = [(f"\\textbf{{{rd(ours)}}}" if float(rd(ours)) == top else rd(ours)), rd(pv(t, o, 'no unit'))]
        for m in PRIOR + ['A trained']:
            v = pv(t, o, m); d = ours - v; lose = d <= -0.05; nloss[m] += lose; nwin[m] += d >= 0.05; r_ = float(rd(v))
            if m in PRIOR: losspairs |= {(t, o)} if lose else set()
            cells.append(('\\cellcolor{lossred}' if lose and m in PRIOR else '') + (f'\\textbf{{{rd(v)}}}' if r_ == top and m in PRIOR else rd(v)) + ('$^{\\dagger}$' if r_ == best and m in PRIOR else ''))
        head = (f'\\multirow{{{len(order)}}}{{*}}{{{NAME[t]}}}' if j == 0 else '') + f' & {name} & '
        LA.append(head + ' & '.join(cells) + '\\\\'); LF.append(head + ' & '.join(rd(pv(t, o, m, 'fpr')) for m in COLS) + '\\\\')
    LA.append('\\bottomrule' if t == TAGS[-1] else '\\midrule'); LF.append(LA[-1])
W['supp_pairs_test.tex'] = '\n'.join(LA) + '\n'; W['supp_pairs_testf.tex'] = '\n'.join(LF) + '\n'
for m in PRIOR + ['A trained']:                                                                           # the cells reproduce the rows of Table 1 (per-ID means, FPR95) and its win/tie/loss counts
    ids = [mean([pv(t, o, m) for o in NAT[t]]) for t in TAGS]; fp = mean([mean([pv(t, o, m, 'fpr') for o in NAT[t]]) for t in TAGS])
    assert [rd(v) for v in ids] == [rd(v) for v in T[m]['ids']] and abs(fp - T[m]['fpr_mean']) < 0.06, (m, ids, T[m]['ids'], fp, T[m]['fpr_mean'])
    assert [nwin[m], 51 - nwin[m] - nloss[m], nloss[m]] == T[m]['cmp'], (m, nwin[m], nloss[m], T[m]['cmp'])
for m, x in (('BURST', O), ('no unit', T['no orbit'])):
    ids = [mean([pv(t, o, m) for o in NAT[t]]) for t in TAGS]; fp = mean([mean([pv(t, o, m, 'fpr') for o in NAT[t]]) for t in TAGS]); assert [rd(v) for v in ids] == [rd(v) for v in x['ids']] and abs(fp - x['fpr_mean']) < 0.06, m
# pairs on which some prior method is at least 0.05 points above BURST (plain rule, no interval): all but two have SVHN as the ID data set; the two others are FashionMNIST pairs on which the kNN head of CFS is higher within the bootstrap interval
rest = sorted(k for k in losspairs if k[0] != 'l6svhn'); num('NLossPlain', str(len(losspairs))); num('NLossPlainSvhn', str(len(losspairs) - len(rest))); num('NLossPlainRest', str(len(rest)))
assert int(NUM['NLossPlainSvhn']) == int(NUM['NLossPairs']) == int(NUM['NLossSvhn']) and len(rest) == 2 and all(t == 'fmnist' and P[t][o]['b'][1:] == ['CFS-kNN', 't'] and P[t][o]['k'][1] == 't' for t, o in rest), rest
assert all(sum(UQ2['auroc'][t][o]['BURST'] - pv(t, o, m) <= -0.05 for m in PRIOR) == 1 for t, o in rest)                                    # on these two pairs the kNN head of CFS is the only prior method above BURST
gp = sorted(pv(t, o, 'CFS-kNN') - UQ2['auroc'][t][o]['BURST'] for t, o in rest); num('LossFmGapMin', rd(gp[0])); num('LossFmGapMax', rd(gp[1]))
# ---------------------------------------------------------------- supplement S.4: ImageNet-1K at 256x256 with the ADM model; data/u256.json = runs/sx/u/paper_u256.json of the GPU server
#   (PROTOCOL_U.md: E1 all images, E2 file probe and image-history controls, E3 symmetry at U, E4 bank size, CFS, addendum 2 = 1,000 images per set for every method, addendum 3 = seconds per image)
assert hashlib.md5(open(f'{D}/u256.json', 'rb').read()).hexdigest() == 'edb886605dfe62fd05459ee4c4a3a5e4', 'u256'
Q = J('u256'); QC, QF, QT = Q['cmp'], Q['full'], Q['time']; TR = dict(QT['rows'])
U2 = TT2['u256']                                                                                   # addendum T2: CFS with the fp16 network like every other row
TR['CFS (diag)'] = dict(TR['CFS (diag)'], sec_per_image=U2['sec']['cfs_diag']); TR['CFS (kNN head)'] = dict(TR['CFS (kNN head)'], sec_per_image=U2['sec']['cfs_knn'])   # the whole pass, as proposed
QCFS = rd(U2['fraction']['cpass_over_full'], 2)
QSETS = ['ssb_hard', 'ninco', 'inaturalist', 'textures', 'openimage_o']; QPRIOR = ['CFS (diag)', 'CFS (kNN head)', 'MSMA*', 'DiffPath', 'GEPC']
QLAB = {'CFS (diag)': 'CFS~\\cite{rouzoumka2026cfs}', 'CFS (kNN head)': 'CFS(kNN ヘッド)~\\cite{rouzoumka2026cfs}', 'MSMA*': 'MSMA型~\\cite{mahmood2021msma}',
        'DiffPath': 'DiffPath~\\cite{heng2024diffpath}', 'GEPC': 'GEPC~\\cite{alexis2026gepc}'}
QCOLS = [('pairs', 'ssb_hard'), ('pairs', 'ninco'), ('near', None), ('pairs', 'inaturalist'), ('pairs', 'textures'), ('pairs', 'openimage_o'), ('far', None), ('near_fpr95', None), ('far_fpr95', None)]
qv = lambda r, c: float(QC['R'][r][c[0]] if c[1] is None else QC['R'][r][c[0]][c[1]]); qlow = lambda c: c[0].endswith('fpr95')
qbest = {c: (min if qlow(c) else max)(qv(r, c) for r in QPRIOR) for c in QCOLS}
assert all(abs(QC['R'][r]['near'] - mean([QC['R'][r]['pairs'][k] for k in QSETS[:2]])) < 1e-9 and abs(QC['R'][r]['far'] - mean([QC['R'][r]['pairs'][k] for k in QSETS[2:]])) < 1e-9 for r in QC['R'])
assert set(QC['n'].values()) == {1000} and QC['R']['BURST']['seeds'] == QC['R']['CFS (diag)']['seeds'] == [0, 1, 2] and QC['R']['GEPC']['seeds'] == [0]
def qcell(r, c):
    v = qv(r, c); s = rd(v)
    if r == 'BURST': return f'\\cellcolor{{firstblue}}\\textbf{{{s}}}' if ((v <= qbest[c]) if qlow(c) else (v >= qbest[c])) else s
    return s + ('$^{\\dagger}$' if r in QPRIOR and v == qbest[c] else '')
QFRAC = rd(QT['burst_fraction']['stopped_over_full'], 2)
def qpass(r):
    if r in ('BURST', 'no unit'): return f'{QFRAC}$^{{\\ddagger}}$'
    n = TR[r]['nfe_per_image']; assert abs(n - round(n)) < 1e-9, (r, n); return str(int(round(n)))
qsec = lambda r: sig2(TR[r]['sec_per_image'])
assert TR['BURST']['nfe_per_image'] == TR['no unit']['nfe_per_image'] == 1 and TR['DiffPath']['nfe_per_image'] == TR['MSMA*']['nfe_per_image'] == 10 and TR['CFS (diag)']['nfe_per_image'] == 1
assert all(e['gpu'] == 'NVIDIA GeForce RTX 2080 Ti' and e['host'] == 'hades' for e in QT['env'].values())
L = ['% written by gen/mk.py from data/u256.json: ImageNet-1K at 256x256 (ADM), 1,000 images per set, the same images for every row; seconds per image on one RTX 2080 Ti (PROTOCOL_U.md, addendum 3)']
for r in QPRIOR: L.append(f'{QLAB[r]} & ' + ' & '.join(qcell(r, c) for c in QCOLS) + f' & {qpass(r)} & {qsec(r)}\\\\' + ('\\midrule' if r == QPRIOR[-1] else ''))
L.append('単位なし(距離のみ) & ' + ' & '.join(qcell('no unit', c) for c in QCOLS) + f" & {qpass('no unit')} & {qsec('no unit')}\\\\")
L.append('\\textbf{Ours：\\method} & ' + ' & '.join(qcell('BURST', c) for c in QCOLS) + f" & {qpass('BURST')} & {qsec('BURST')}\\\\\\bottomrule")
W['supp_u256.tex'] = '\n'.join(L) + '\n'
man = lambda n: f'{n // 10000}万{n % 10000 if n % 10000 else ""}' if n >= 10000 else str(n)          # 45000 -> 4万5000 (as the text writes counts)
QG = Q['cfg']; num('UtNb', str(QG['n_blocks'])); num('UtU', str(QG['i_U'] + 1)); num('UtX', str(QG['i_X'] + 1)); num('UtResU', str(QG['res_U'])); assert QG['n_bank'] == 10000 and QG['sigma'] == 0.01
num('UtDf', rd(QF['d_g']['0'][0])); num('UtDz', rd(QF['d_g']['0'][1])); num('UtTrU', rd(Q['sym']['at_U'][Q['sym']['order'].index('transp')])); assert Q['sym']['upright'] == QG['i_U']
for nm, r in (('Knn', 'CFS (kNN head)'), ('Diag', 'CFS (diag)'), ('Ms', 'MSMA*'), ('Dp', 'DiffPath'), ('Gp', 'GEPC'), ('Nu', 'no unit')):
    for h in ('near', 'far'): lo, hi = QC['ci'][f'BURST - {r} {h}']; num(f'UtCi{nm}{h.capitalize()}Lo', rd(lo)); num(f'UtCi{nm}{h.capitalize()}Hi', rd(hi))
assert all(v[0] > 0 for v in QC['ci'].values()) and max(QPRIOR, key=lambda r: QC['R'][r]['near']) == 'CFS (kNN head)' and max(QPRIOR, key=lambda r: QC['R'][r]['far']) == 'CFS (diag)'
assert [c for c in QCOLS if qcell('BURST', c).startswith('\\cellcolor')] == [c for c in QCOLS if c != ('pairs', 'openimage_o')] and max(QPRIOR, key=lambda r: QC['R'][r]['pairs']['openimage_o']) == 'CFS (diag)'
num('UtSecBurst', qsec('BURST')); num('UtSecFull', sig2(QT['full_pass_fp16']['sec_per_image'])); num('UtFrac', QFRAC); num('UtSecCfsHalf', sig2(QT['cfs_fp16']['diag']['sec_per_image'])); num('UtSecCfs', qsec('CFS (diag)')); num('UtFracCfs', QCFS)
rat = lambda r: TR[r]['sec_per_image'] / TR['BURST']['sec_per_image']; SLOW = ('MSMA*', 'DiffPath', 'GEPC')
num('UtRatioCfs', rd(rat('CFS (diag)'), 0)); num('UtRatioMin', rd(min(rat(r) for r in SLOW), 0)); num('UtRatioMax', rd(max(rat(r) for r in SLOW), 0)); num('UtGepcNfe', qpass('GEPC'))
num('UtGepcT', ', '.join(str(t) for t in QC['cost']['GEPC']['t'])); num('UtGepcKept', ', '.join(str(t) for t in QC['cost']['GEPC']['kept_t']))
assert QC['cost']['DiffPath']['gmm'] == {'GMM__covariance_type': 'diag', 'GMM__max_iter': 200, 'GMM__n_components': 50} and QC['cost']['MSMA*']['gmm'] == {'GMM__covariance_type': 'tied', 'GMM__max_iter': 200, 'GMM__n_components': 50}
FR = QF['R']; num('UtFullNear', rd(FR['burst']['near'])); num('UtFullFar', rd(FR['burst']['far'])); num('UtFullNuNear', rd(FR['nounit']['near'])); num('UtFullNuFar', rd(FR['nounit']['far']))
for h in ('near', 'far'): lo, hi = QF['ci'][f'burst - nounit {h}']; num(f'UtFullGain{h.capitalize()}Lo', rd(lo)); num(f'UtFullGain{h.capitalize()}Hi', rd(hi))
num('UtFullNid', man(QF['n']['imagenet'])); no = [QF['n'][k] for k in QSETS]; num('UtFullNoodMin', man(min(no))); num('UtFullNoodMax', man(max(no))); assert QF['seeds'] == [0, 1, 2]
num('UtFreshNear', rd(QF['fresh']['burst']['near'])); num('UtFreshFar', rd(QF['fresh']['burst']['far']))
ns = [1000, 2000, 5000, 10000, 20000, 50000, 100000]; BK = Q['bank']; bn = [BK[f'N={n} burst']['near'] for n in ns]; bf_ = [BK[f'N={n} burst']['far'] for n in ns]; uf = [BK[f'N={n} nounit']['far'] for n in ns]
num('UtBankNearMin', rd(min(bn))); num('UtBankNearMax', rd(max(bn))); num('UtBankFarMin', rd(min(bf_))); num('UtBankFarMax', rd(max(bf_))); num('UtBankNuFarFirst', rd(uf[0])); num('UtBankNuFarLast', rd(uf[-1]))
CT = Q['ctl']['R']; num('UtHalfSsbNone', rd(CT['none']['burst']['pairs']['ssb_hard'])); num('UtHalfSsb', rd(CT['half']['burst']['pairs']['ssb_hard']))
num('UtHalfNincoNone', rd(CT['none']['burst']['pairs']['ninco'])); num('UtHalfNinco', rd(CT['half']['burst']['pairs']['ninco'])); assert CT['half']['burst']['n_id'] == 5000
PB = Q['ctl']['probe']; num('UtProbeSsb', rd(PB['ssb_hard'])); num('UtProbeMin', rd(min(PB[k] for k in QSETS[1:]))); num('UtProbeMax', rd(max(PB[k] for k in QSETS[1:])))
HD = Q['ctl']['header']; num('UtSsbShortMax', rd(HD['ssb_hard']['short_pct'][4], 0)); num('UtInShortGe', rd(100 * HD['imagenet']['frac_short_ge_256'])); assert HD['ssb_hard']['frac_short_ge_256'] == 0
# ---------------------------------------------------------------- supplement S.4, figure: the amplitude profile of the 256x256 model (data/u256_amp.json = runs/sx/u/amp256.json of the GPU server, code/sx_u_amp.py:
#   the mean over images of the amplitude of every block up to X, from the stored E3 features; 1,000 images per set, noise seed 0; ID test images as given and transposed, the five OOD sets as given)
assert hashlib.md5(open(f'{D}/u256_amp.json', 'rb').read()).hexdigest() == 'ba587a892e04c5b29ded4acbbaa027e2', 'u256_amp'
QA = J('u256_amp'); QAR = QA['rows']; NB_ = len(QA['labels']); assert NB_ == QA['i_X'] + 1 == 27 and all(v['n'] == 1000 for v in QAR.values())
REG = [l.split('_')[1][0] for l in QA['labels']]; IM = REG.index('m'); assert REG == ['e'] * IM + ['m'] + ['d'] * (NB_ - IM - 1)          # encoder blocks, the middle block, decoder blocks up to X
avg = lambda ks, f: [mean([QAR[k][f][i] for k in ks]) for i in range(NB_)]
CURV = {f: [QAR['id'][f], QAR['transp'][f], avg(['ssb_hard', 'ninco'], f), avg(['inaturalist', 'textures', 'openimage_o'], f)] for f in ('raw_mean', 'z_mean')}
STY = ['black', 'navyc', 'redc', 'redc, densely dashed']
crd = lambda v: ' '.join(f'({i + 1},{x:.3f})' for i, x in enumerate(v))
def bline(x): return f'\\draw[black!40, densely dashed, line width=0.6pt] (axis cs:{x},\\pgfkeysvalueof{{/pgfplots/ymin}}) -- (axis cs:{x},\\pgfkeysvalueof{{/pgfplots/ymax}});'   # the encoder / decoder boundary
def vline(x, lab, pos): return (f'\\draw[black!55, densely dotted, line width=0.6pt] (axis cs:{x},\\pgfkeysvalueof{{/pgfplots/ymin}}) -- (axis cs:{x},\\pgfkeysvalueof{{/pgfplots/ymax}})'
                                + (f' node[pos={pos}, right, inner sep=1pt, font=\\figlab, text=black!75] {{{lab}}};' if lab else ';'))
L = ['% written by gen/mk.py from data/u256_amp.json (ImageNet-1K at 256x256, ADM: the mean over images of the amplitude of every block up to X; 1,000 images per set, noise seed 0)',
     '\\begin{tikzpicture}',
     '\\begin{groupplot}[group style={group size=2 by 1, horizontal sep=17mm}, width=79mm, height=47mm, tick label style={font=\\figlab}, title style={font=\\scriptsize, yshift=-1.5mm, text height=1.6ex, text depth=0.3ex},',
     '  xlabel style={font=\\figlab}, ylabel style={font=\\figlab}, xlabel={ブロック(入力側 $\\rightarrow$ X)}, every axis plot/.append style={line width=0.7pt},',
     '  legend style={font=\\figlab, draw=none, fill=none, legend columns=4, /tikz/every even column/.append style={column sep=3mm}}]']
for j, (f, title, yl) in enumerate((('raw_mean', '(a) 振幅 $a_h$', '画像についての平均'), ('z_mean', '(b) train 画像でそろえた振幅 $(a_h-\\bar{a}_h)/\\mathrm{sd}_h$', None))):
    L.append(f'\\nextgroupplot[title={{{title}}}' + (f', ylabel={{{yl}}}, legend to name=ampleg]' if yl else ']'))
    L.append(bline(IM + 1)); L.append(vline(QA['i_U'] + 1, 'U', 0.08))
    for v, st in zip(CURV[f], STY): L.append(f'\\addplot[{st}] coordinates {{{crd(v)}}};')
    if j == 0: L.append('\\legend{分布内(test 画像), 同じ画像の転置, 分布外(near の平均), 分布外(far の平均)}')
L += ['\\end{groupplot}', '\\end{tikzpicture}\\\\[-0.5mm]', '\\pgfplotslegendfromname{ampleg}']
W['figs/fig_amp256.tex'] = '\n'.join(L) + '\n'
dz = [QAR['transp']['z_mean'][i] - QAR['id']['z_mean'][i] for i in range(NB_)]
num('UtAmpTrEnc', rd(max(abs(x) for x in dz[:IM]), 2)); num('UtAmpTrDec', rd(max(abs(x) for x in dz[IM + 1:]), 2)); num('UtAmpNb', str(NB_)); num('UtAmpMid', str(IM + 1))
nz = CURV['z_mean'][2]; fz = CURV['z_mean'][3]; num('UtAmpOodPos', str(sum(1 for i in range(NB_) if nz[i] > 0 or fz[i] > 0)))
assert max(abs(x) for x in dz[:IM]) < 0.1 < max(abs(x) for x in dz[IM + 1:])
# ---------------------------------------------------------------- supplement S.2, figure: the amplitude profiles of the five ID models (data/prof5.json = runs/sx/prof5.json of the GPU server, code/sx_s2_prof.py:
#   stored features of runs/sx/nt/feat/s0/<tag>/ap, noise seed 0; ID test images (test2), train images transposed, natural OOD sets of the test split (mean of the set means))
assert hashlib.md5(open(f'{D}/prof5.json', 'rb').read()).hexdigest() == 'b422adc54b922a441887a5928548ac59', 'prof5'
PF = J('prof5')
def bound(t):                                        # x of the encoder / decoder boundary: the middle block if the model has one, else between the last encoder block and the first decoder block
    lab = BLK[t]['lab']; reg = [l[0] for l in lab]
    return (reg.index('m') + 1) if 'm' in reg else (reg.index('d') + 0.5)
cz = lambda v: ' '.join(f'({i + 1},{"nan" if x is None else f"{x:.3f}"})' for i, x in enumerate(v))
L = ['% written by gen/mk.py from data/prof5.json (the five ID models of the main text: mean over images of the amplitude of every block up to X; noise seed 0)',
     '\\begin{tikzpicture}',
     '\\begin{groupplot}[group style={group size=5 by 2, horizontal sep=7.5mm, vertical sep=5mm}, width=41mm, height=31mm, unbounded coords=discard, tick label style={font=\\figlab}, title style={font=\\scriptsize, yshift=-1.5mm, text height=1.6ex, text depth=0.3ex},',
     '  xlabel style={font=\\figlab}, ylabel style={font=\\figlab}, xlabel={ブロック(入力側 $\\rightarrow$ X)}, every axis plot/.append style={line width=0.7pt},',
     '  legend style={font=\\figlab, draw=none, fill=none, legend columns=3, /tikz/every even column/.append style={column sep=3mm}}]']
for row, (suf, yl) in enumerate((('raw', '振幅 $a_h$'), ('z', '$(a_h-\\bar{a}_h)/\\mathrm{sd}_h$'))):
    for k, t in enumerate(TAGS):
        v = PF[t]; assert len(v['id_z']) == v['n_profile'] == v['i_X'] + 1 and BLK[t]['iu'] == v['i_U'] and BLK[t]['ix'] == v['i_X'] and v['n_id'] == 500 and v['n_bank'] == (10000 if t == 'in64' else 50000)
        L.append('\\nextgroupplot[' + (f'title={{{NAME[t]}}}, xlabel={{}}' if row == 0 else '') + (f', ylabel={{{yl}}}' if k == 0 else '') + (', legend to name=profleg' if row == 0 and k == 0 else '') + ']')
        L.append(bline(bound(t))); L.append(vline(v['i_U'] + 1, 'U', 0.08))
        msk = lambda w: [None if zz is None else x for x, zz in zip(w, v['id_z'])]          # the 1x1 blocks of the SVHN model (the same amplitude for every image) carry no point in either row; the line joins the blocks before and after them (unbounded coords=discard), so that the curve is not cut
        for key, st in (('id', 'black'), ('tr', 'navyc'), ('ood', 'redc')): L.append(f'\\addplot[{st}] coordinates {{{cz(msk(v[key + "_" + suf]))}}};')
        if row == 0 and k == 0: L.append('\\legend{分布内の test 画像, 転置した train 画像, 自然画像の分布外集合(平均)}')
L += ['\\end{groupplot}', '\\end{tikzpicture}\\\\[-0.5mm]', '\\pgfplotslegendfromname{profleg}']
W['figs/fig_prof5.tex'] = '\n'.join(L) + '\n'
early = max(abs(x) for t in TAGS for x in PF[t]['tr_z'][:3] if x is not None); num('ProfTrEarlyMax', rd(early, 2)); assert early < 0.25
for t in TAGS:                                       # the largest shift of the transposed train images is in a decoder block, and there the OOD sets are shifted to the same (lower) side
    v = PF[t]; zz = [abs(x) if x is not None else -1 for x in v['tr_z']]; j = zz.index(max(zz))
    assert BLK[t]['lab'][j][0] == 'd' and v['tr_z'][j] < 0 and v['ood_z'][j] < 0, (t, j, v['tr_z'][j], v['ood_z'][j])
assert [i for i, x in enumerate(PF['l6svhn']['id_z']) if x is None] == [4, 5, 6] and all(x is not None for t in TAGS if t != 'l6svhn' for x in PF[t]['id_z'])
num('PriorHead', ' & '.join(SHORT[m] for m in PRIOR))                                                  # the column heads of the per-pair tables of the test split
W['numbers.tex'] = '% written by gen/mk.py\n' + ''.join(f'\\newcommand{{\\n{k}}}{{{v}}}\n' for k, v in NUM.items())
USED = ['numbers.tex', 'tab_main.tex', 'tab_unit.tex', 'tab_ctrl.tex',                                 # the main text
        'supp_models.tex', 'supp_pairs_conf.tex', 'supp_pairs_test.tex', 'supp_pairs_testf.tex', 'figs/fig_blk.tex', 'supp_u256.tex', 'figs/fig_amp256.tex', 'figs/fig_prof5.tex']   # the supplement (pages 10-16); the other tables are computed and checked but not written
assert set(USED) <= set(W), sorted(set(USED) - set(W))
for fn in USED: open(os.path.join(OUT, fn), 'w', encoding='utf-8').write(W[fn])
print('written', len(USED), 'files;', len(NUM), 'numbers')
print('pairs where a prior method is above Ours (test):', [(NAME[t], SETN.get(o, o), b) for t, o, b in LOSS])
for k in ('OursT', 'OursLoT', 'OursHiT', 'OursC', 'UdT', 'HfT', 'FprT', 'PriorT', 'GapPriorT', 'GapPriorLoT', 'GapPriorHiT', 'PriorWinT', 'PriorTieT', 'PriorLossT', 'TrainedT', 'GapTrainedT', 'NoUnitT', 'GapNoUnitT', 'SevenT', 'GapSevenT', 'SevenWinT', 'SevenTieT', 'SevenLossT',
          'ValTrOne', 'ValTrTwo', 'ValNoneOne', 'ValNoneTwo', 'ValFullTrOne', 'ValFullTrTwo', 'ValOwnOne', 'ValOwnTwo', 'PassX', 'AllX', 'NLossPairs', 'NLossSvhn', 'NSameU', 'AucTrMin', 'RhoRows', 'SwapRatioMin', 'SwapRatioMax', 'SwapRhoMin', 'SwapRhoMax', 'EqTrHfMin', 'EqTrHfMax'): print(k, NUM[k], end=' | ')
print()
