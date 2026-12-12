import json
import os
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

HERE = os.path.dirname(os.path.abspath(__file__))


def plot_band(band, path):
    fig, ax = plt.subplots(figsize=(5.5, 3.2))
    n = len(band)
    offset, height = 0.14, 0.18

    ax.axvline(1.0, color='0.5', lw=0.8, zorder=1)
    for i, f in enumerate(band):
        y = n - 1 - i
        y_img, y_aug = y + offset, y - offset
        xm = f['kappa_removal_min'] / f['kappa']
        xf = f['band_lo'] / f['kappa']
        xs5 = f['kappa_aug_same5'] / f['kappa']
        xall = f['kappa_knob'] / f['kappa']

        ax.barh(y_img, 1.0 - xm, left=xm, height=height, color='C0', zorder=3)
        ax.plot([xf, xm], [y_img, y_img], color='C0', lw=1.0, zorder=3)
        ax.plot([xf, xf], [y_img - 0.12, y_img + 0.12], color='C0', lw=1.4, zorder=3)

        ax.barh(y_aug, 1.0 - xs5, left=xs5, height=height, color='C1', zorder=3)
        ax.annotate(
            '', xy=(xall, y_aug), xytext=(xs5, y_aug),
            arrowprops=dict(arrowstyle='->', color='C1', lw=1.4, shrinkA=0, shrinkB=0),
            zorder=4,
        )

    ax.set_xscale('log', base=2)
    ax.set_xlim(1 / 16 * 0.9, 1.08)
    ax.set_ylim(-0.6, n - 0.3)
    ax.set_xticks([1 / 16, 1 / 8, 1 / 4, 1 / 2, 1])
    ax.set_xticklabels(['1/16', '1/8', '1/4', '1/2', '1'])
    ax.set_yticks(range(n))
    ax.set_yticklabels([f'$w_{n - i}$' for i in range(n)])
    ax.set_xlabel(r"$\kappa' / \kappa$")
    ax.grid(axis='x', linestyle=':', alpha=0.5)

    handles = [
        Patch(facecolor='C0', label='strongest 5% removal'),
        Line2D([0], [0], color='C0', lw=1.4, marker='|', markersize=8, label=r'floor $1 - \eta_f$ (theorem)'),
        Patch(facecolor='C1', label=r'$s = 0.3 \to 1$ on those 5%'),
        Line2D([0], [0], color='C1', lw=1.4, marker='<', markersize=5, label=r'$s = 0.3 \to 1$ on all images'),
    ]
    ax.legend(handles=handles, loc='lower center', bbox_to_anchor=(0.5, 1.02), ncol=2, frameon=False, fontsize=8.5)

    fig.tight_layout()
    fig.savefig(path, dpi=300, bbox_inches='tight')
    plt.close(fig)


def plot_tune_vs_filter(tune, path):
    x = np.array(tune['removed'])
    cf = np.mean(tune['acc100_filter_only'], axis=1)
    ct = np.mean(tune['acc100_tune_then_filter'], axis=1)

    fig, ax = plt.subplots(figsize=(5.2, 3.3))
    ax.plot(x, ct, color='C1', lw=2.0, label='tune augmentation first')
    ax.plot(x, cf, color='C0', lw=2.0, label='filter only')

    ax.annotate(
        '', xy=(0, ct[0] - 0.3), xytext=(0, cf[0] + 0.3),
        arrowprops=dict(arrowstyle='->', color='0.2', lw=1.0, shrinkA=0, shrinkB=0),
    )
    ax.text(0.8, 0.5 * (cf[0] + ct[0]), f'+{ct[0] - cf[0]:.1f} points', va='center', fontsize=9)

    ax.set_xlim(-1, 30.5)
    ax.set_ylim(39, 66)
    ax.set_xticks([0, 10, 20, 30])
    ax.set_yticks([40, 45, 50, 55, 60, 65])
    ax.set_xlabel('images removed by filtering (%)')
    ax.set_ylabel('accuracy (%)')
    ax.grid(True, linestyle=':', alpha=0.5)
    ax.legend(loc='lower right')

    fig.tight_layout()
    fig.savefig(path, dpi=300, bbox_inches='tight')
    plt.close(fig)


def main():
    with open(os.path.join(HERE, 'practice_data.json')) as fh:
        data = json.load(fh)
    p3 = os.path.join(HERE, 'fig3_band.png')
    p4 = os.path.join(HERE, 'fig4_tune_vs_filter.png')
    plot_band(data['band'], p3)
    plot_tune_vs_filter(data['tune'], p4)
    print(f"Saved {p3}")
    print(f"Saved {p4}")


if __name__ == '__main__':
    main()
