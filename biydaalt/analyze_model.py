"""
Measure HRNet vs SimpleBaseline-ResNet: parameters, GFLOPs, latency, and the
per-branch resolutions. Writes biydaalt/results/*.json|png (used by make_ppt.py).

  python biydaalt/analyze_model.py
"""
import argparse
import json
import os
import sys
import time

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import torch
from thop import profile

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
sys.path.insert(0, os.path.join(ROOT, 'lib'))
from config import cfg, update_config  # noqa: E402
import models                          # noqa: E402

OUT = os.path.join(os.path.dirname(__file__), 'results')
os.makedirs(OUT, exist_ok=True)

CONFIGS = {
    'ResNet-50  256x192': ('coco/resnet/res50_256x192_d256x3_adam_lr1e-3.yaml', 'pose_resnet'),
    'ResNet-152 256x192': ('coco/resnet/res152_256x192_d256x3_adam_lr1e-3.yaml', 'pose_resnet'),
    'HRNet-W32  256x192': ('coco/hrnet/w32_256x192_adam_lr1e-3.yaml', 'pose_hrnet'),
    'HRNet-W32  384x288': ('coco/hrnet/w32_384x288_adam_lr1e-3.yaml', 'pose_hrnet'),
    'HRNet-W48  256x192': ('coco/hrnet/w48_256x192_adam_lr1e-3.yaml', 'pose_hrnet'),
}
# Published COCO val2017 AP (flip test, AP-56.4 detector) from the repo README
PAPER_GFLOPS = {'ResNet-50  256x192': 8.9, 'ResNet-152 256x192': 15.7, 'HRNet-W32  256x192': 7.1,
                'HRNet-W32  384x288': 16.0, 'HRNet-W48  256x192': 14.6}
PAPER_AP = {'ResNet-50  256x192': 70.4, 'ResNet-152 256x192': 72.0, 'HRNet-W32  256x192': 74.4,
            'HRNet-W32  384x288': 75.8, 'HRNet-W48  256x192': 75.1}


def load(cfg_rel, arch):
    a = argparse.Namespace(cfg=os.path.join(ROOT, 'experiments', cfg_rel), opts=['MODEL.INIT_WEIGHTS', 'False'],
                           modelDir='', logDir='', dataDir='', prevModelDir='')
    update_config(cfg, a)
    m = getattr(models, arch).get_pose_net(cfg, is_train=False).eval()
    return m, (cfg.MODEL.IMAGE_SIZE[1], cfg.MODEL.IMAGE_SIZE[0])


@torch.no_grad()
def latency(m, hw, dev, n=30, warm=5):
    x = torch.randn(1, 3, *hw, device=dev)
    for _ in range(warm):
        m(x)
    if dev.type == 'cuda':
        torch.cuda.synchronize()
    t = time.perf_counter()
    for _ in range(n):
        m(x)
    if dev.type == 'cuda':
        torch.cuda.synchronize()
    return (time.perf_counter() - t) / n * 1000


def main():
    dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    gpu = torch.cuda.get_device_name(0) if dev.type == 'cuda' else 'CPU'
    print('device:', gpu)
    rows = []
    for name, (c, arch) in CONFIGS.items():
        m, hw = load(c, arch)
        params = sum(p.numel() for p in m.parameters()) / 1e6
        macs, _ = profile(m, inputs=(torch.randn(1, 3, *hw),), verbose=False)
        m = m.to(dev)
        ms = latency(m, hw, dev)
        r = dict(name=name, params_M=round(params, 1), gflops=round(macs / 1e9, 1),
                 latency_ms=round(ms, 1), paper_gflops=PAPER_GFLOPS[name], paper_ap=PAPER_AP[name])
        print(r)
        rows.append(r)
        del m
        if dev.type == 'cuda':
            torch.cuda.empty_cache()
    json.dump(dict(device=gpu, rows=rows), open(os.path.join(OUT, 'metrics.json'), 'w'), indent=2)

    # ---- chart 1: accuracy vs cost -------------------------------------------------
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
    for r in rows:
        col = '#1f77b4' if 'HRNet' in r['name'] else '#d9822b'
        ax[0].scatter(r['params_M'], r['paper_ap'], s=140, c=col, zorder=3)
        ax[0].annotate(r['name'].replace('  ', ' '), (r['params_M'], r['paper_ap']),
                       textcoords='offset points', xytext=(6, -12), fontsize=8)
        ax[1].scatter(r['paper_gflops'], r['paper_ap'], s=140, c=col, zorder=3)
        ax[1].annotate(r['name'].replace('  ', ' '), (r['paper_gflops'], r['paper_ap']),
                       textcoords='offset points', xytext=(6, -12), fontsize=8)
    ax[0].set_xlabel('Parameters (M)'); ax[1].set_xlabel('GFLOPs (paper / README)')
    for a in ax:
        a.set_ylabel('COCO val2017 AP (paper)'); a.grid(alpha=.3); a.set_ylim(69, 77)
    ax[0].set_title('Accuracy vs. size'); ax[1].set_title('Accuracy vs. compute')
    plt.tight_layout(); plt.savefig(os.path.join(OUT, 'acc_vs_cost.png'), dpi=160); plt.close()

    # ---- chart 2: measured latency -------------------------------------------------
    fig, ax = plt.subplots(figsize=(7, 3.8))
    names = [r['name'].replace('  ', ' ') for r in rows]
    cols = ['#1f77b4' if 'HRNet' in n else '#d9822b' for n in names]
    b = ax.barh(names, [r['latency_ms'] for r in rows], color=cols)
    ax.bar_label(b, fmt='%.1f ms', padding=3, fontsize=9)
    ax.set_xlabel(f'Latency, batch 1 ({gpu})'); ax.invert_yaxis(); ax.grid(axis='x', alpha=.3)
    ax.set_xlim(0, max(r['latency_ms'] for r in rows) * 1.2)
    plt.tight_layout(); plt.savefig(os.path.join(OUT, 'latency.png'), dpi=160); plt.close()

    # ---- chart 3: parallel multi-resolution branches (W32, 256x192) ----------------
    fig, ax = plt.subplots(figsize=(10, 4))
    chans, res = [32, 64, 128, 256], [(64, 48), (32, 24), (16, 12), (8, 6)]
    starts = [0, 1, 2, 3]  # stage in which the branch appears
    stage_x = [0, 1.3, 3.0, 5.3]
    for i, (c, (h, w), s) in enumerate(zip(chans, res, starts)):
        y = 3 - i
        x0 = stage_x[s]
        ax.plot([x0, 7.2], [y, y], color='#1f77b4', lw=3 + (3 - i) * .0)
        ax.text(7.35, y, f'{h}x{w}  C={c}', va='center', fontsize=10)
        ax.text(x0 - .08, y, f'1/{4 * 2 ** i}', ha='right', va='center', fontsize=9, color='#555')
    for sx, lab in zip([1.3, 3.0, 5.3], ['Stage 2', 'Stage 3', 'Stage 4']):
        ax.axvline(sx, color='#bbb', ls='--', lw=1); ax.text(sx + .05, 3.55, lab, fontsize=9)
    for sx, k in zip([2.1, 4.1, 6.3], [1, 4, 3]):  # exchange units (modules per stage)
        ax.text(sx, -.55, f'{k} fusion module(s)', ha='center', fontsize=8, color='#a33')
        for yy in range(3):
            ax.annotate('', (sx, 2 - yy + .15), (sx, 3 - yy - .15), arrowprops=dict(arrowstyle='<->', color='#d9822b'))
    ax.text(0.0, 3.55, 'Stem + Stage 1', fontsize=9)
    ax.set_xlim(-.5, 8.8); ax.set_ylim(-.9, 3.9); ax.axis('off')
    ax.set_title('HRNet-W32: high-res branch kept to the end; lower-res branches added in parallel', fontsize=10)
    plt.tight_layout(); plt.savefig(os.path.join(OUT, 'branches.png'), dpi=160); plt.close()
    print('wrote', OUT)


if __name__ == '__main__':
    main()
