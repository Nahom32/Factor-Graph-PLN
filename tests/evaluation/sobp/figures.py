"""Render the paired development summary from archived CSVs."""
import csv
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

FOLDER = Path(__file__).resolve().parents[3]/'benchmarks/calibration'
BLUE, GREEN = '#345a97', '#00836c'


def read(name):
    with (FOLDER/name).open() as f:
        return list(csv.DictReader(f))


def finish(fig, name):
    for ax in fig.axes:
        ax.spines[['right','top','left']].set_visible(False)
        ax.grid(axis='x', color='#dde4ea')
        ax.set_axisbelow(True)
        ax.tick_params(length=0, pad=6)
    fig.savefig(FOLDER/name, dpi=180, bbox_inches='tight')
    plt.close(fig)


def simulation():
    rows = read('summary.csv')
    fig, axes = plt.subplots(2, 2, figsize=(10, 5.8), layout='constrained')
    panels = [('mean_error','Mean absolute error'), ('ms','Median query time (ms)'),
              ('covered','Latent coverage'), ('width','Mean interval width')]
    for ax, (metric, label) in zip(axes.flat, panels):
        for i, (design, color) in enumerate([('independent',BLUE), ('shared',GREEN)]):
            subset = [r for r in rows if r['design'] == design and r[metric]]
            ax.scatter([float(r[metric]) for r in subset],
                       [j+.21*i for j in range(len(subset))],
                       label=design.title(), color=color, marker='o' if not i else 'D', s=36)
        ax.set_yticks([j+.105 for j in range(len(subset))], [r['method'] for r in subset])
        ax.invert_yaxis()
        ax.set_title(label, loc='left', weight='bold')
        if metric == 'covered':
            ax.axvline(.95, color='#a94b25', ls='--')
            ax.set_xlim(.78, 1)
        else:
            ax.set_xlim(left=-.03*ax.get_xlim()[1])
    axes[0,0].legend(frameon=False, loc='lower right')
    finish(fig, 'simulation.png')


def ranking():
    rows = read('ranking.csv')
    fig, axes = plt.subplots(1, 2, figsize=(9, 2.9), layout='constrained')
    metrics = ['precision','recall','mrr','accuracy']
    for ax, budget in zip(axes, ['2','1']):
        for i, r in enumerate(r for r in rows if r['budget']==budget):
            ax.barh([j+.34*i for j in range(4)], [float(r[k]) for k in metrics],
                    height=.32, color=[BLUE,GREEN][i], label=['Mean','Mean − SD'][i])
        ax.set_yticks([j+.17 for j in range(4)], ['Precision','Recall','MRR','Accuracy'])
        ax.invert_yaxis()
        ax.set_xlim(0,1)
        ax.set_title(f"{int(float(r['answered']))} of 36 answered", weight='bold')
    axes[0].legend(loc='upper center', bbox_to_anchor=(1.15,-.12), ncol=2, frameon=False)
    finish(fig, 'ranking.png')


if __name__ == '__main__':
    simulation()
    ranking()
