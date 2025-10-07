#!/usr/bin/env python3

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.patches import FancyBboxPatch
from matplotlib.gridspec import GridSpec
import seaborn as sns
from mpl_toolkits.mplot3d import Axes3D
from matplotlib.colors import LinearSegmentedColormap
import matplotlib.cm as cm
from scipy import stats
from scipy.interpolate import griddata
from datetime import datetime
import os
import warnings
warnings.filterwarnings('ignore')

plt.rcParams.update({
    'font.size': 11,
    'font.family': 'serif',
    'font.serif': ['Times New Roman', 'DejaVu Serif'],
    'axes.labelsize': 12,
    'axes.titlesize': 13,
    'xtick.labelsize': 10,
    'ytick.labelsize': 10,
    'legend.fontsize': 10,
    'figure.titlesize': 14,
    'axes.grid': True,
    'grid.alpha': 0.3,
    'axes.axisbelow': True,
    'savefig.dpi': 300,
    'savefig.bbox': 'tight',
    'savefig.pad_inches': 0.1
})

class ScientificVisualizationSystem:

    def __init__(self, output_dir='wykresy_praca'):
        self.output_dir = output_dir
        self.training_data = None
        self.test_results = {}

        self.dirs = {
            'main': output_dir,
            'training': os.path.join(output_dir, '01_dane_treningowe'),
            'workspace': os.path.join(output_dir, '02_przestrzen_robocza'),
            'accuracy': os.path.join(output_dir, '03_dokladnosc'),
            'repeatability': os.path.join(output_dir, '04_powtarzalnosc'),
            'dynamics': os.path.join(output_dir, '05_dynamika'),
            'comparison': os.path.join(output_dir, '06_porownania'),
            'heatmaps': os.path.join(output_dir, '07_mapy_ciepla'),
            'statistics': os.path.join(output_dir, '08_statystyki')
        }

        for dir_path in self.dirs.values():
            os.makedirs(dir_path, exist_ok=True)

        print(f"System wizualizacji zainicjalizowany")
        print(f"   Folder glowny: {output_dir}/")
        print(f"   Podfoldery utworzone: {len(self.dirs)-1}")

    def load_training_data(self, csv_file='nn_robot_data_final_grid2.csv'):
        try:
            self.training_data = pd.read_csv(csv_file)
            print(f"Wczytano dane treningowe: {len(self.training_data)} probek")

            print("\nANALIZA DANYCH TRENINGOWYCH:")
            print(f"   Zakres X: [{self.training_data['eff_pos_x'].min():.3f}, {self.training_data['eff_pos_x'].max():.3f}] m")
            print(f"   Zakres Y: [{self.training_data['eff_pos_y'].min():.3f}, {self.training_data['eff_pos_y'].max():.3f}] m")
            print(f"   Zakres Z: [{self.training_data['eff_pos_z'].min():.3f}, {self.training_data['eff_pos_z'].max():.3f}] m")

            for i in range(1, 7):
                col = f'motor{i}_cmd'
                print(f"   Motor {i}: [{self.training_data[col].min():.0f}, {self.training_data[col].max():.0f}]")

            return True
        except Exception as e:
            print(f"Blad wczytywania danych: {e}")
            return False

    def plot_training_workspace_3d(self):
        if self.training_data is None:
            print("Najpierw wczytaj dane treningowe!")
            return

        fig = plt.figure(figsize=(14, 10))

        ax = fig.add_subplot(111, projection='3d')

        x = self.training_data['eff_pos_x'] * 1000
        y = self.training_data['eff_pos_y'] * 1000
        z = self.training_data['eff_pos_z'] * 1000

        scatter = ax.scatter(x, y, z, c=z, cmap='viridis', s=1, alpha=0.6)

        ax.set_xlabel('X [mm]', labelpad=10)
        ax.set_ylabel('Y [mm]', labelpad=10)
        ax.set_zlabel('Z [mm]', labelpad=10)
        ax.set_title('Przestrzen robocza - dane treningowe', pad=20, fontsize=14, fontweight='bold')

        cbar = plt.colorbar(scatter, ax=ax, pad=0.1, shrink=0.8)
        cbar.set_label('Wysokosc Z [mm]', rotation=270, labelpad=20)

        ax.grid(True, alpha=0.3)

        ax.view_init(elev=20, azim=45)

        filename = os.path.join(self.dirs['training'], 'workspace_3d.png')
        plt.savefig(filename, dpi=300, bbox_inches='tight')
        plt.savefig(filename.replace('.png', '.pdf'), bbox_inches='tight')
        plt.close()

        print(f"Zapisano: {filename}")

    def plot_training_projections(self):
        if self.training_data is None:
            return

        fig, axes = plt.subplots(1, 3, figsize=(18, 5))

        x = self.training_data['eff_pos_x'] * 1000
        y = self.training_data['eff_pos_y'] * 1000
        z = self.training_data['eff_pos_z'] * 1000

        h1 = axes[0].hexbin(x, y, gridsize=30, cmap='YlOrRd', mincnt=1)
        axes[0].set_xlabel('X [mm]')
        axes[0].set_ylabel('Y [mm]')
        axes[0].set_title('Projekcja XY')
        axes[0].set_aspect('equal')
        plt.colorbar(h1, ax=axes[0], label='Liczba probek')

        h2 = axes[1].hexbin(x, z, gridsize=30, cmap='YlGnBu', mincnt=1)
        axes[1].set_xlabel('X [mm]')
        axes[1].set_ylabel('Z [mm]')
        axes[1].set_title('Projekcja XZ')
        axes[1].set_aspect('equal')
        plt.colorbar(h2, ax=axes[1], label='Liczba probek')

        h3 = axes[2].hexbin(y, z, gridsize=30, cmap='RdPu', mincnt=1)
        axes[2].set_xlabel('Y [mm]')
        axes[2].set_ylabel('Z [mm]')
        axes[2].set_title('Projekcja YZ')
        axes[2].set_aspect('equal')
        plt.colorbar(h3, ax=axes[2], label='Liczba probek')

        plt.suptitle('Projekcje przestrzeni roboczej', fontsize=14, fontweight='bold', y=1.02)

        filename = os.path.join(self.dirs['workspace'], 'workspace_projections.png')
        plt.savefig(filename, dpi=300, bbox_inches='tight')
        plt.savefig(filename.replace('.png', '.pdf'), bbox_inches='tight')
        plt.close()

        print(f"Zapisano: {filename}")

    def plot_motor_distributions(self):
        if self.training_data is None:
            return

        fig, axes = plt.subplots(2, 3, figsize=(15, 10))
        axes = axes.flatten()

        colors = ['#FF6B6B', '#4ECDC4', '#45B7D1', '#96CEB4', '#FFEAA7', '#DDA0DD']

        for i in range(6):
            motor_col = f'motor{i+1}_cmd'
            data = self.training_data[motor_col]

            axes[i].hist(data, bins=30, density=True, alpha=0.7, color=colors[i], edgecolor='black')

            kde_data = np.linspace(data.min(), data.max(), 100)
            kde = stats.gaussian_kde(data)
            axes[i].plot(kde_data, kde(kde_data), 'r-', linewidth=2, label='KDE')

            mean_val = data.mean()
            std_val = data.std()
            axes[i].axvline(mean_val, color='black', linestyle='--', linewidth=1.5, label=f'μ={mean_val:.1f}')
            axes[i].axvline(mean_val - std_val, color='gray', linestyle=':', linewidth=1)
            axes[i].axvline(mean_val + std_val, color='gray', linestyle=':', linewidth=1)

            axes[i].set_xlabel('Kat')
            axes[i].set_ylabel('Gestosc prawdopodobienstwa')
            axes[i].set_title(f'Silnik {i+1}', fontweight='bold')
            axes[i].legend()
            axes[i].grid(True, alpha=0.3)

        plt.suptitle('Rozklady komend silnikow w danych treningowych', fontsize=14, fontweight='bold')
        plt.tight_layout()

        filename = os.path.join(self.dirs['training'], 'motor_distributions.png')
        plt.savefig(filename, dpi=300, bbox_inches='tight')
        plt.savefig(filename.replace('.png', '.pdf'), bbox_inches='tight')
        plt.close()

        print(f"Zapisano: {filename}")

    def plot_motor_correlations(self):
        if self.training_data is None:
            return

        motor_cols = [f'motor{i}_cmd' for i in range(1, 7)]
        motor_data = self.training_data[motor_cols]

        motor_data.columns = [f'M{i}' for i in range(1, 7)]

        corr_matrix = motor_data.corr()

        fig, ax = plt.subplots(figsize=(10, 8))

        mask = np.triu(np.ones_like(corr_matrix, dtype=bool), k=1)
        sns.heatmap(corr_matrix, mask=mask, annot=True, fmt='.3f',
                   cmap='coolwarm', center=0, vmin=-1, vmax=1,
                   square=True, linewidths=1, cbar_kws={"shrink": 0.8},
                   ax=ax)

        ax.set_title('Macierz korelacji komend silnikow', fontsize=14, fontweight='bold', pad=20)

        filename = os.path.join(self.dirs['statistics'], 'motor_correlations.png')
        plt.savefig(filename, dpi=300, bbox_inches='tight')
        plt.savefig(filename.replace('.png', '.pdf'), bbox_inches='tight')
        plt.close()

        print(f"Zapisano: {filename}")

    def plot_workspace_density_slices(self, n_slices=5):
        if self.training_data is None:
            return

        x = self.training_data['eff_pos_x'] * 1000
        y = self.training_data['eff_pos_y'] * 1000
        z = self.training_data['eff_pos_z'] * 1000

        z_min, z_max = z.min(), z.max()
        z_levels = np.linspace(z_min, z_max, n_slices + 2)[1:-1]

        fig, axes = plt.subplots(1, n_slices, figsize=(20, 4))
        if n_slices == 1:
            axes = [axes]

        for i, z_level in enumerate(z_levels):
            mask = np.abs(z - z_level) < 10
            x_slice = x[mask]
            y_slice = y[mask]

            if len(x_slice) > 10:
                h = axes[i].hexbin(x_slice, y_slice, gridsize=20, cmap='hot', mincnt=1)
                axes[i].set_xlabel('X [mm]')
                if i == 0:
                    axes[i].set_ylabel('Y [mm]')
                axes[i].set_title(f'Z = {z_level:.0f} mm', fontsize=10)
                axes[i].set_aspect('equal')
                plt.colorbar(h, ax=axes[i], label='Gestosc')

        plt.suptitle('Przekroje przestrzeni roboczej na roznych wysokosciach',
                    fontsize=14, fontweight='bold')
        plt.tight_layout()

        filename = os.path.join(self.dirs['workspace'], 'workspace_density_slices.png')
        plt.savefig(filename, dpi=300, bbox_inches='tight')
        plt.savefig(filename.replace('.png', '.pdf'), bbox_inches='tight')
        plt.close()

        print(f"Zapisano: {filename}")

    def plot_repeatability_results(self, test_results):
        if 'repeatability' not in test_results:
            print("Brak danych testu powtarzalnosci")
            return

        data = test_results['repeatability']

        fig, axes = plt.subplots(2, 2, figsize=(14, 12))

        if data.get('errors'):
            axes[0, 0].boxplot(data['errors'], labels=[f'P{i+1}' for i in range(len(data['errors']))])
            axes[0, 0].set_xlabel('Pozycja testowa')
            axes[0, 0].set_ylabel('Blad pozycjonowania [mm]')
            axes[0, 0].set_title('Rozklad bledow pozycjonowania')
            axes[0, 0].grid(True, alpha=0.3)

            mean_errors = [np.mean(e) for e in data['errors']]
            axes[0, 0].plot(range(1, len(mean_errors)+1), mean_errors, 'r--', label='Srednia')
            axes[0, 0].legend()

        if data.get('measurements'):
            all_measurements = np.vstack(data['measurements'])
            all_targets = np.vstack([np.tile(pos, (len(m), 1))
                                     for pos, m in zip(data['positions'], data['measurements'])])

            errors_by_axis = all_measurements - all_targets

            parts = axes[0, 1].violinplot([errors_by_axis[:, 0],
                                          errors_by_axis[:, 1],
                                          errors_by_axis[:, 2]],
                                         positions=[1, 2, 3],
                                         showmeans=True, showmedians=True)

            axes[0, 1].set_xticks([1, 2, 3])
            axes[0, 1].set_xticklabels(['X', 'Y', 'Z'])
            axes[0, 1].set_ylabel('Blad [mm]')
            axes[0, 1].set_title('Rozklad bledow wedlug osi')
            axes[0, 1].grid(True, alpha=0.3)
            axes[0, 1].axhline(y=0, color='k', linestyle='-', linewidth=0.5)

        if data.get('measurements'):
            for i, (target, measurements) in enumerate(zip(data['positions'], data['measurements'])):
                axes[1, 0].scatter(measurements[:, 0], measurements[:, 1],
                                 alpha=0.6, s=30, label=f'Pozycja {i+1}')
                axes[1, 0].scatter(target[0], target[1], marker='x', s=100,
                                 color='red', linewidths=2)

            axes[1, 0].set_xlabel('X [mm]')
            axes[1, 0].set_ylabel('Y [mm]')
            axes[1, 0].set_title('Rozrzut pozycji XY')
            axes[1, 0].legend()
            axes[1, 0].grid(True, alpha=0.3)
            axes[1, 0].set_aspect('equal')

        if data.get('errors'):
            all_errors = [e for errors in data['errors'] for e in errors]
            axes[1, 1].hist(all_errors, bins=30, edgecolor='black', alpha=0.7, color='skyblue')
            axes[1, 1].axvline(np.mean(all_errors), color='red', linestyle='--',
                              linewidth=2, label=f'μ = {np.mean(all_errors):.2f} mm')
            axes[1, 1].axvline(np.mean(all_errors) + np.std(all_errors),
                              color='orange', linestyle=':', linewidth=1.5)
            axes[1, 1].axvline(np.mean(all_errors) - np.std(all_errors),
                              color='orange', linestyle=':', linewidth=1.5,
                              label=f'σ = {np.std(all_errors):.2f} mm')
            axes[1, 1].set_xlabel('Blad [mm]')
            axes[1, 1].set_ylabel('Liczba pomiarow')
            axes[1, 1].set_title('Histogram bledow pozycjonowania')
            axes[1, 1].legend()
            axes[1, 1].grid(True, alpha=0.3)

        plt.suptitle('Analiza powtarzalnosci pozycjonowania', fontsize=14, fontweight='bold')
        plt.tight_layout()

        filename = os.path.join(self.dirs['repeatability'], 'repeatability_analysis.png')
        plt.savefig(filename, dpi=300, bbox_inches='tight')
        plt.savefig(filename.replace('.png', '.pdf'), bbox_inches='tight')
        plt.close()

        print(f"Zapisano: {filename}")

    def plot_accuracy_heatmap(self, test_positions, test_errors):

        fig, axes = plt.subplots(1, 3, figsize=(18, 5))

        positions = np.array(test_positions)
        errors = np.array(test_errors)

        xi = np.linspace(positions[:, 0].min(), positions[:, 0].max(), 50)
        yi = np.linspace(positions[:, 1].min(), positions[:, 1].max(), 50)
        Xi, Yi = np.meshgrid(xi, yi)

        try:
            Zi = griddata((positions[:, 0], positions[:, 1]), errors,
                         (Xi, Yi), method='cubic', fill_value=np.nan)
        except:
            Zi = griddata((positions[:, 0], positions[:, 1]), errors,
                         (Xi, Yi), method='linear', fill_value=np.nan)

        im1 = axes[0].contourf(Xi, Yi, Zi, levels=20, cmap='RdYlGn_r')
        axes[0].scatter(positions[:, 0], positions[:, 1], c='black', s=20, alpha=0.5)
        axes[0].set_xlabel('X [mm]')
        axes[0].set_ylabel('Y [mm]')
        axes[0].set_title('Mapa bledow - plaszczyzna XY')
        axes[0].set_aspect('equal')
        plt.colorbar(im1, ax=axes[0], label='Blad [mm]')

        xi = np.linspace(positions[:, 0].min(), positions[:, 0].max(), 50)
        zi = np.linspace(positions[:, 2].min(), positions[:, 2].max(), 50)
        Xi, Zi_grid = np.meshgrid(xi, zi)

        try:
            Zi_err = griddata((positions[:, 0], positions[:, 2]), errors,
                             (Xi, Zi_grid), method='cubic', fill_value=np.nan)
        except:
            Zi_err = griddata((positions[:, 0], positions[:, 2]), errors,
                             (Xi, Zi_grid), method='linear', fill_value=np.nan)

        im2 = axes[1].contourf(Xi, Zi_grid, Zi_err, levels=20, cmap='RdYlGn_r')
        axes[1].scatter(positions[:, 0], positions[:, 2], c='black', s=20, alpha=0.5)
        axes[1].set_xlabel('X [mm]')
        axes[1].set_ylabel('Z [mm]')
        axes[1].set_title('Mapa bledow - plaszczyzna XZ')
        axes[1].set_aspect('equal')
        plt.colorbar(im2, ax=axes[1], label='Blad [mm]')

        yi = np.linspace(positions[:, 1].min(), positions[:, 1].max(), 50)
        zi = np.linspace(positions[:, 2].min(), positions[:, 2].max(), 50)
        Yi, Zi_grid = np.meshgrid(yi, zi)

        try:
            Zi_err = griddata((positions[:, 1], positions[:, 2]), errors,
                             (Yi, Zi_grid), method='cubic', fill_value=np.nan)
        except:
            Zi_err = griddata((positions[:, 1], positions[:, 2]), errors,
                             (Yi, Zi_grid), method='linear', fill_value=np.nan)

        im3 = axes[2].contourf(Yi, Zi_grid, Zi_err, levels=20, cmap='RdYlGn_r')
        axes[2].scatter(positions[:, 1], positions[:, 2], c='black', s=20, alpha=0.5)
        axes[2].set_xlabel('Y [mm]')
        axes[2].set_ylabel('Z [mm]')
        axes[2].set_title('Mapa bledow - plaszczyzna YZ')
        axes[2].set_aspect('equal')
        plt.colorbar(im3, ax=axes[2], label='Blad [mm]')

        plt.suptitle('Mapy ciepla dokladnosci pozycjonowania', fontsize=14, fontweight='bold')
        plt.tight_layout()

        filename = os.path.join(self.dirs['heatmaps'], 'accuracy_heatmap.png')
        plt.savefig(filename, dpi=300, bbox_inches='tight')
        plt.savefig(filename.replace('.png', '.pdf'), bbox_inches='tight')
        plt.close()

        print(f"Zapisano: {filename}")

    def plot_drift_analysis(self, drift_data):
        if not drift_data or 'timestamps' not in drift_data:
            return

        fig = plt.figure(figsize=(15, 10))
        gs = GridSpec(3, 2, figure=fig)

        time_min = np.array(drift_data['timestamps']) / 60
        positions = np.array(drift_data['positions'])
        deviations = drift_data['deviations']

        ax1 = fig.add_subplot(gs[0, :])
        ax1.plot(time_min, deviations, 'b-', linewidth=2, marker='o', markersize=4)
        ax1.fill_between(time_min, 0, deviations, alpha=0.3)
        ax1.set_xlabel('Czas [min]')
        ax1.set_ylabel('Dryf calkowity [mm]')
        ax1.set_title('Dryf pozycji w czasie', fontweight='bold')
        ax1.grid(True, alpha=0.3)

        z = np.polyfit(time_min, deviations, 1)
        p = np.poly1d(z)
        ax1.plot(time_min, p(time_min), "r--", alpha=0.7,
                label=f'Trend: {z[0]:.4f} mm/min')
        ax1.legend()

        ax2 = fig.add_subplot(gs[1, :])
        reference_pos = positions[0]
        drift_x = positions[:, 0] - reference_pos[0]
        drift_y = positions[:, 1] - reference_pos[1]
        drift_z = positions[:, 2] - reference_pos[2]

        ax2.plot(time_min, drift_x, 'r-', label='X', linewidth=1.5, alpha=0.8)
        ax2.plot(time_min, drift_y, 'g-', label='Y', linewidth=1.5, alpha=0.8)
        ax2.plot(time_min, drift_z, 'b-', label='Z', linewidth=1.5, alpha=0.8)
        ax2.set_xlabel('Czas [min]')
        ax2.set_ylabel('Dryf skladowy [mm]')
        ax2.set_title('Dryf wedlug osi', fontweight='bold')
        ax2.legend()
        ax2.grid(True, alpha=0.3)
        ax2.axhline(y=0, color='k', linestyle='-', linewidth=0.5)

        ax3 = fig.add_subplot(gs[2, 0])
        ax3.hist(deviations, bins=20, edgecolor='black', alpha=0.7, color='lightblue')
        ax3.axvline(np.mean(deviations), color='red', linestyle='--',
                   linewidth=2, label=f'μ = {np.mean(deviations):.3f} mm')
        ax3.set_xlabel('Dryf [mm]')
        ax3.set_ylabel('Liczba pomiarow')
        ax3.set_title('Rozklad wartosci dryfu')
        ax3.legend()
        ax3.grid(True, alpha=0.3)

        ax4 = fig.add_subplot(gs[2, 1])
        if len(deviations) > 10:
            from scipy.fft import fft, fftfreq

            detrended = deviations - p(time_min)

            N = len(detrended)
            yf = fft(detrended)
            xf = fftfreq(N, d=time_min[1]-time_min[0] if len(time_min) > 1 else 1)

            positive_freq_idx = xf > 0

            ax4.plot(xf[positive_freq_idx], 2.0/N * np.abs(yf[positive_freq_idx]))
            ax4.set_xlabel('Czestotliwosc [1/min]')
            ax4.set_ylabel('Amplituda')
            ax4.set_title('Analiza czestotliwosciowa dryfu')
            ax4.grid(True, alpha=0.3)

        plt.suptitle('Kompleksowa analiza dryfu pozycji', fontsize=14, fontweight='bold')
        plt.tight_layout()

        filename = os.path.join(self.dirs['dynamics'], 'drift_analysis.png')
        plt.savefig(filename, dpi=300, bbox_inches='tight')
        plt.savefig(filename.replace('.png', '.pdf'), bbox_inches='tight')
        plt.close()

        print(f"Zapisano: {filename}")

    def plot_measurement_modes_comparison(self, comparison_data):
        if not comparison_data:
            return

        fig, axes = plt.subplots(2, 2, figsize=(14, 12))

        full_board_stds = comparison_data.get('full_board', {}).get('stds', [])
        single_marker_stds = comparison_data.get('single_marker', {}).get('stds', [])
        differences = comparison_data.get('differences', [])

        if full_board_stds and single_marker_stds:
            max_stds_full = [np.max(s) for s in full_board_stds]
            max_stds_single = [np.max(s) for s in single_marker_stds]

            bp = axes[0, 0].boxplot([max_stds_full, max_stds_single],
                                    labels=['Pelna tablica', 'Pojedynczy marker'],
                                    patch_artist=True)

            colors = ['lightblue', 'lightcoral']
            for patch, color in zip(bp['boxes'], colors):
                patch.set_facecolor(color)

            axes[0, 0].set_ylabel('Max odchylenie standardowe [mm]')
            axes[0, 0].set_title('Porownanie stabilnosci pomiarow')
            axes[0, 0].grid(True, alpha=0.3)

        if differences:
            axes[0, 1].hist(differences, bins=20, edgecolor='black', alpha=0.7, color='orange')
            axes[0, 1].axvline(np.mean(differences), color='red', linestyle='--',
                              linewidth=2, label=f'μ = {np.mean(differences):.3f} mm')
            axes[0, 1].set_xlabel('Roznica miedzy trybami [mm]')
            axes[0, 1].set_ylabel('Liczba pomiarow')
            axes[0, 1].set_title('Rozklad roznic miedzy trybami pomiaru')
            axes[0, 1].legend()
            axes[0, 1].grid(True, alpha=0.3)

        if comparison_data.get('full_board', {}).get('positions'):
            positions_full = np.array(comparison_data['full_board']['positions'])
            axes[1, 0].scatter(positions_full[:, 0], positions_full[:, 1],
                             alpha=0.6, s=50, c='blue', label='Pelna tablica')
            axes[1, 0].set_xlabel('X [mm]')
            axes[1, 0].set_ylabel('Y [mm]')
            axes[1, 0].set_title('Pozycje zmierzone - pelna tablica')
            axes[1, 0].legend()
            axes[1, 0].grid(True, alpha=0.3)
            axes[1, 0].set_aspect('equal')

        if comparison_data.get('single_marker', {}).get('positions'):
            positions_single = np.array(comparison_data['single_marker']['positions'])
            axes[1, 1].scatter(positions_single[:, 0], positions_single[:, 1],
                             alpha=0.6, s=50, c='red', label='Pojedynczy marker')
            axes[1, 1].set_xlabel('X [mm]')
            axes[1, 1].set_ylabel('Y [mm]')
            axes[1, 1].set_title('Pozycje zmierzone - pojedynczy marker')
            axes[1, 1].legend()
            axes[1, 1].grid(True, alpha=0.3)
            axes[1, 1].set_aspect('equal')

        plt.suptitle('Porownanie trybow pomiaru pozycji', fontsize=14, fontweight='bold')
        plt.tight_layout()

        filename = os.path.join(self.dirs['comparison'], 'measurement_modes_comparison.png')
        plt.savefig(filename, dpi=300, bbox_inches='tight')
        plt.savefig(filename.replace('.png', '.pdf'), bbox_inches='tight')
        plt.close()

        print(f"Zapisano: {filename}")

    def plot_hysteresis_analysis(self, hysteresis_data):
        if not hysteresis_data or 'hysteresis_errors' not in hysteresis_data:
            return

        fig, axes = plt.subplots(2, 2, figsize=(14, 10))

        positions = np.array(hysteresis_data['positions'])
        from_above = np.array(hysteresis_data['approach_from_above'])
        from_below = np.array(hysteresis_data['approach_from_below'])
        hysteresis_errors = hysteresis_data['hysteresis_errors']

        for i in range(len(positions)):
            axes[0, 0].plot([0, 1], [from_above[i, 0], from_below[i, 0]],
                          'r-', alpha=0.5, linewidth=1)
            axes[0, 0].plot([2, 3], [from_above[i, 1], from_below[i, 1]],
                          'g-', alpha=0.5, linewidth=1)
            axes[0, 0].plot([4, 5], [from_above[i, 2], from_below[i, 2]],
                          'b-', alpha=0.5, linewidth=1)

        axes[0, 0].scatter([0]*len(from_above), from_above[:, 0], c='red', marker='^', s=50, label='X z gory')
        axes[0, 0].scatter([1]*len(from_below), from_below[:, 0], c='red', marker='v', s=50, label='X z dolu')
        axes[0, 0].scatter([2]*len(from_above), from_above[:, 1], c='green', marker='^', s=50, label='Y z gory')
        axes[0, 0].scatter([3]*len(from_below), from_below[:, 1], c='green', marker='v', s=50, label='Y z dolu')
        axes[0, 0].scatter([4]*len(from_above), from_above[:, 2], c='blue', marker='^', s=50, label='Z z gory')
        axes[0, 0].scatter([5]*len(from_below), from_below[:, 2], c='blue', marker='v', s=50, label='Z z dolu')

        axes[0, 0].set_xticks([0.5, 2.5, 4.5])
        axes[0, 0].set_xticklabels(['X', 'Y', 'Z'])
        axes[0, 0].set_ylabel('Pozycja [mm]')
        axes[0, 0].set_title('Porownanie pozycji z roznych kierunkow')
        axes[0, 0].grid(True, alpha=0.3)

        axes[0, 1].hist(hysteresis_errors, bins=15, edgecolor='black', alpha=0.7, color='purple')
        axes[0, 1].axvline(np.mean(hysteresis_errors), color='red', linestyle='--',
                          linewidth=2, label=f'μ = {np.mean(hysteresis_errors):.3f} mm')
        axes[0, 1].set_xlabel('Blad histerezy [mm]')
        axes[0, 1].set_ylabel('Liczba pomiarow')
        axes[0, 1].set_title('Rozklad bledow histerezy')
        axes[0, 1].legend()
        axes[0, 1].grid(True, alpha=0.3)

        axes[1, 0].scatter(positions[:, 2], hysteresis_errors, s=100, alpha=0.6, c='purple')
        axes[1, 0].set_xlabel('Pozycja Z [mm]')
        axes[1, 0].set_ylabel('Blad histerezy [mm]')
        axes[1, 0].set_title('Histereza w funkcji wysokosci')
        axes[1, 0].grid(True, alpha=0.3)

        z = np.polyfit(positions[:, 2], hysteresis_errors, 1)
        p = np.poly1d(z)
        axes[1, 0].plot(positions[:, 2], p(positions[:, 2]), "r--", alpha=0.7)

        axes[1, 1].quiver(from_above[:, 0], from_above[:, 1],
                         from_below[:, 0] - from_above[:, 0],
                         from_below[:, 1] - from_above[:, 1],
                         hysteresis_errors, cmap='hot', scale_units='xy', scale=1)
        axes[1, 1].set_xlabel('X [mm]')
        axes[1, 1].set_ylabel('Y [mm]')
        axes[1, 1].set_title('Wektory histerezy w plaszczyznie XY')
        axes[1, 1].set_aspect('equal')
        axes[1, 1].grid(True, alpha=0.3)

        plt.suptitle('Analiza histerezy pozycjonowania', fontsize=14, fontweight='bold')
        plt.tight_layout()

        filename = os.path.join(self.dirs['accuracy'], 'hysteresis_analysis.png')
        plt.savefig(filename, dpi=300, bbox_inches='tight')
        plt.savefig(filename.replace('.png', '.pdf'), bbox_inches='tight')
        plt.close()

        print(f"Zapisano: {filename}")

    def plot_summary_statistics(self, all_test_results):

        fig = plt.figure(figsize=(16, 10))
        gs = GridSpec(3, 3, figure=fig)

        ax_card = fig.add_subplot(gs[0, :])
        ax_card.axis('off')

        rect = FancyBboxPatch((0.05, 0.1), 0.9, 0.8,
                              boxstyle="round,pad=0.02",
                              facecolor='lightblue',
                              edgecolor='navy',
                              linewidth=2,
                              alpha=0.3)
        ax_card.add_patch(rect)

        ax_card.text(0.5, 0.7, 'KARTA WYNIKOW ROBOTA CONTINUUM',
                    ha='center', va='center', fontsize=16, fontweight='bold')

        stats_text = []

        if 'repeatability' in all_test_results:
            stats = all_test_results['repeatability'].get('stats', {})
            if stats:
                stats_text.append(f"Powtarzalnosc: {stats.get('mean_std', 0):.2f} mm")
                stats_text.append(f"Max blad pozycji: {stats.get('max_error', 0):.2f} mm")

        if 'hysteresis' in all_test_results:
            hysteresis_errors = all_test_results['hysteresis'].get('hysteresis_errors', [])
            if hysteresis_errors:
                stats_text.append(f"Srednia histereza: {np.mean(hysteresis_errors):.2f} mm")

        if 'drift' in all_test_results:
            drift_stats = all_test_results['drift'].get('stats', {})
            if drift_stats:
                stats_text.append(f"Dryf maksymalny: {drift_stats.get('max_drift', 0):.2f} mm")
                stats_text.append(f"Szybkosc dryfu: {drift_stats.get('drift_rate', 0):.4f} mm/min")

        stats_str = '\n'.join(stats_text) if stats_text else 'Brak danych testowych'
        ax_card.text(0.5, 0.3, stats_str, ha='center', va='center', fontsize=11)

        if all_test_results:
            ax_bar = fig.add_subplot(gs[1, :])
            categories = []
            values = []

            if 'repeatability' in all_test_results:
                stats = all_test_results['repeatability'].get('stats', {})
                if stats:
                    categories.extend(['Powtarzalnosc\n(std)', 'Max blad\npozycji'])
                    values.extend([stats.get('mean_std', 0), stats.get('max_error', 0)])

            if 'hysteresis' in all_test_results:
                h_errors = all_test_results['hysteresis'].get('hysteresis_errors', [])
                if h_errors:
                    categories.append('Srednia\nhistereza')
                    values.append(np.mean(h_errors))

            if 'drift' in all_test_results:
                drift_stats = all_test_results['drift'].get('stats', {})
                if drift_stats:
                    categories.append('Max\ndryf')
                    values.append(drift_stats.get('max_drift', 0))

            if categories:
                colors_bar = ['green' if v < 2 else 'orange' if v < 5 else 'red' for v in values]
                bars = ax_bar.bar(categories, values, color=colors_bar, alpha=0.7, edgecolor='black')
                ax_bar.set_ylabel('Blad [mm]')
                ax_bar.set_title('Podsumowanie wynikow testow', fontweight='bold')
                ax_bar.grid(True, alpha=0.3, axis='y')

                for bar, val in zip(bars, values):
                    height = bar.get_height()
                    ax_bar.text(bar.get_x() + bar.get_width()/2., height,
                              f'{val:.2f}',
                              ha='center', va='bottom')

                ax_bar.axhline(y=1, color='green', linestyle='--', alpha=0.5, label='Doskonaly (<1mm)')
                ax_bar.axhline(y=2, color='orange', linestyle='--', alpha=0.5, label='Dobry (<2mm)')
                ax_bar.axhline(y=5, color='red', linestyle='--', alpha=0.5, label='Akceptowalny (<5mm)')
                ax_bar.legend(loc='upper right')

        plt.suptitle('Podsumowanie testow robota', fontsize=14, fontweight='bold')
        plt.tight_layout()

        filename = os.path.join(self.dirs['statistics'], 'summary_statistics.png')
        plt.savefig(filename, dpi=300, bbox_inches='tight')
        plt.savefig(filename.replace('.png', '.pdf'), bbox_inches='tight')
        plt.close()

        print(f"Zapisano: {filename}")

    def generate_all_plots(self, test_results=None):

        print("\n" + "="*60)
        print(" GENEROWANIE WYKRESOW DO PRACY")
        print("="*60)

        if self.training_data is not None:
            print("\nWykresy danych treningowych...")
            try:
                self.plot_training_workspace_3d()
                self.plot_training_projections()
                self.plot_motor_distributions()
                self.plot_motor_correlations()
                self.plot_workspace_density_slices()
            except Exception as e:
                print(f"Blad w wykresach treningowych: {e}")

        if test_results:
            print("\nWykresy wynikow testow...")

            try:
                if 'repeatability' in test_results:
                    self.plot_repeatability_results(test_results)

                if 'drift' in test_results:
                    self.plot_drift_analysis(test_results['drift'])

                if 'hysteresis' in test_results:
                    self.plot_hysteresis_analysis(test_results['hysteresis'])

                if 'mode_comparison' in test_results:
                    self.plot_measurement_modes_comparison(test_results['mode_comparison'])

                self.plot_summary_statistics(test_results)
            except Exception as e:
                print(f"Blad w wykresach testow: {e}")

        print(f"\nWszystkie wykresy zapisane w: {self.output_dir}/")
        print("   Dostepne formaty: PNG (300 DPI) oraz PDF")

        total_plots = sum([len(files) for r, d, files in os.walk(self.output_dir)
                          if any(f.endswith('.png') for f in files)])
        print(f"   Lacznie wygenerowano: {total_plots} wykresow")
