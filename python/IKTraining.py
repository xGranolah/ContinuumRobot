import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader, random_split
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import joblib
import os
from datetime import datetime
import json
import warnings
warnings.filterwarnings('ignore')


plt.rcParams['figure.dpi'] = 100
plt.rcParams['savefig.dpi'] = 300
plt.rcParams['font.size'] = 10
plt.rcParams['axes.labelsize'] = 11
plt.rcParams['axes.titlesize'] = 12
plt.rcParams['xtick.labelsize'] = 9
plt.rcParams['ytick.labelsize'] = 9
plt.rcParams['legend.fontsize'] = 9
plt.rcParams['figure.titlesize'] = 13
sns.set_style("whitegrid")


class Config:
    """
    Klasa konfiguracyjna zawierająca wszystkie hiperparametry systemu.
    """
    DATA_FILE = 'nn_robot_data_final_grid2.csv'

    MODELS_BASE_DIR = 'trained_models'

    def __init__(self):
        timestamp = datetime.now().strftime('%Y-%m-%d_%H-%M-%S')
        self.MODEL_DIR = os.path.join(self.MODELS_BASE_DIR, f"run_{timestamp}")



    # Hiperparametry treningu
    BATCH_SIZE = 128
    LEARNING_RATE_SEG1 = 0.0015
    LEARNING_RATE_SEG2 = 0.0012
    NUM_EPOCHS = 800
    TRAIN_SPLIT = 0.85
    VALIDATION_SPLIT = 0.10

    # Architektura sieci neuronowych
    HIDDEN_DIMS_SEGMENT1 = [256, 512, 256]
    HIDDEN_DIMS_SEGMENT2 = [256, 512, 256]

    DROPOUT_RATE = 0.15
    WEIGHT_DECAY = 1e-6

    # Parametry optymalizacji
    EARLY_STOPPING_PATIENCE = 60
    LR_REDUCTION_PATIENCE = 25
    LR_REDUCTION_FACTOR = 0.5
    MIN_LR = 1e-7

    USE_ORIENTATION_DATA = False 


    # Parametry fizyczne robota
    MIN_MOTOR_POSITION = -160
    MAX_MOTOR_POSITION = 0
    X_BOUNDS = [-250.0, 0.0]
    Y_BOUNDS = [-150.0, 150.0]
    Z_BOUNDS = [-250.0, 0.0]

    USE_CUDA = torch.cuda.is_available()
    SEED = 42

def set_seed(seed):
    """Ustaw seed dla reprodukowalności wyników."""
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

def calculate_statistics(data, name=""):
    """Oblicz statystyki opisowe dla danych."""
    stats = {
        'name': name,
        'mean': np.mean(data),
        'std': np.std(data),
        'min': np.min(data),
        'max': np.max(data),
        'median': np.median(data),
        'q25': np.percentile(data, 25),
        'q75': np.percentile(data, 75)
    }
    return stats

class DualSegmentDataset(Dataset):
    """
    Dataset dla dwusegmentowej kinematyki odwrotnej robota continuum.
    
    Attributes:
        data: DataFrame z danymi treningowymi
        base_inputs: Wejścia (pozycja + opcjonalnie orientacja)
        segment1_outputs: Komendy dla segmentu 1 (silniki 1,3,5)
        segment2_outputs: Komendy dla segmentu 2 (silniki 2,4,6)
    """
    
    def __init__(self, csv_file, use_orientation=True, verbose=True):
        self.data = pd.read_csv(csv_file)
        
        if verbose:
            print(f"Wczytano {len(self.data)} próbek danych")
            print(f"Kolumny: {list(self.data.columns)}")
        
        if use_orientation:
            self.base_inputs = self.data[['eff_pos_x', 'eff_pos_y', 'eff_pos_z', 
                                          'eff_ori_x', 'eff_ori_y', 'eff_ori_z', 'eff_ori_w']].values
            self.input_names = ['X[m]', 'Y[m]', 'Z[m]', 'Qx', 'Qy', 'Qz', 'Qw']
        else:
            self.base_inputs = self.data[['eff_pos_x', 'eff_pos_y', 'eff_pos_z']].values
            self.input_names = ['X[m]', 'Y[m]', 'Z[m]']
        
        # Wyjścia dla segmentu 1 (silniki 1, 3, 5)
        self.segment1_outputs = self.data[['motor1_cmd', 'motor3_cmd', 'motor5_cmd']].values
        
        # Wyjścia dla segmentu 2 (silniki 2, 4, 6)
        self.segment2_outputs = self.data[['motor2_cmd', 'motor4_cmd', 'motor6_cmd']].values
        
        if verbose:
            self._print_statistics()
        
        # Normalizacja danych - osobne skalery dla każdego segmentu
        self.scaler_input = StandardScaler()
        self.scaler_segment1 = StandardScaler()
        self.scaler_segment2 = StandardScaler()
        
        self.base_inputs_normalized = self.scaler_input.fit_transform(self.base_inputs)
        self.segment1_outputs_normalized = self.scaler_segment1.fit_transform(self.segment1_outputs)
        self.segment2_outputs_normalized = self.scaler_segment2.fit_transform(self.segment2_outputs)
        
    def _print_statistics(self):
        """Wyświetl statystyki danych."""
        print("\n" + "="*60)
        print("STATYSTYKI DANYCH:")
        print("="*60)
        
        # Statystyki pozycji
        pos_data = self.base_inputs[:, :3] * 1000  
        print(f"\nPozycja efektora [mm]:")
        print(f"  X: min={pos_data[:,0].min():.1f}, max={pos_data[:,0].max():.1f}, "
              f"mean={pos_data[:,0].mean():.1f}±{pos_data[:,0].std():.1f}")
        print(f"  Y: min={pos_data[:,1].min():.1f}, max={pos_data[:,1].max():.1f}, "
              f"mean={pos_data[:,1].mean():.1f}±{pos_data[:,1].std():.1f}")
        print(f"  Z: min={pos_data[:,2].min():.1f}, max={pos_data[:,2].max():.1f}, "
              f"mean={pos_data[:,2].mean():.1f}±{pos_data[:,2].std():.1f}")
        
        print(f"\nKomendy silników [stopnie]:")
        print(f"  Segment 1 (M1,M3,M5): "
              f"min={self.segment1_outputs.min():.1f}, max={self.segment1_outputs.max():.1f}")
        print(f"  Segment 2 (M2,M4,M6): "
              f"min={self.segment2_outputs.min():.1f}, max={self.segment2_outputs.max():.1f}")
    
    def __len__(self):
        return len(self.data)
    
    def __getitem__(self, idx):
        return {
            'base_input': torch.FloatTensor(self.base_inputs_normalized[idx]),
            'segment1_output': torch.FloatTensor(self.segment1_outputs_normalized[idx]),
            'segment2_output': torch.FloatTensor(self.segment2_outputs_normalized[idx]),
            'original_input': torch.FloatTensor(self.base_inputs[idx]),
            'original_seg1': torch.FloatTensor(self.segment1_outputs[idx]),
            'original_seg2': torch.FloatTensor(self.segment2_outputs[idx])
        }
    
    def get_scalers(self):
        """Zwróć słownik ze skalerami."""
        return {
            'input': self.scaler_input,
            'segment1': self.scaler_segment1,
            'segment2': self.scaler_segment2
        }

class SegmentIKNet(nn.Module):
    """
    Sieć neuronowa dla pojedynczego segmentu kinematyki odwrotnej.
    
    Architektura:
    - Warstwy fully-connected z BatchNorm i Dropout
    - Aktywacja ReLU
    - Inicjalizacja Kaiming He
    """
    
    def __init__(self, input_size, output_size, hidden_dims, dropout_rate=0.2):
        super(SegmentIKNet, self).__init__()
        
        self.input_size = input_size
        self.output_size = output_size
        self.hidden_dims = hidden_dims
        
        layers = []
        prev_size = input_size
        
        for i, hidden_size in enumerate(hidden_dims):
            layers.extend([
                nn.Linear(prev_size, hidden_size),
                nn.BatchNorm1d(hidden_size),
                nn.ReLU(),
                nn.Dropout(dropout_rate)
            ])
            prev_size = hidden_size
        
        layers.append(nn.Linear(prev_size, output_size))
        
        self.network = nn.Sequential(*layers)
        self._initialize_weights()
    
    def _initialize_weights(self):
        """Inicjalizacja wag metodą Kaiming He."""
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.BatchNorm1d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
    
    def forward(self, x):
        return self.network(x)
    
    def count_parameters(self):
        """Policz liczbę parametrów modelu."""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

def train_segment1(model, dataloader, criterion, optimizer, device):
    """
    Trenuj model segmentu 1.
    
    Returns:
        avg_loss: Średnia strata na epoce
        predictions: Lista predykcji dla analizy
    """
    model.train()
    total_loss = 0
    all_predictions = []
    all_targets = []
    
    for batch in dataloader:
        inputs = batch['base_input'].to(device)
        targets = batch['segment1_output'].to(device)
        
        # Forward pass
        outputs = model(inputs)
        loss = criterion(outputs, targets)
        
        # Backward pass
        optimizer.zero_grad()
        loss.backward()
        
        # Gradient clipping
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        
        optimizer.step()
        
        total_loss += loss.item()
        all_predictions.extend(outputs.detach().cpu().numpy())
        all_targets.extend(targets.detach().cpu().numpy())
    
    return total_loss / len(dataloader), np.array(all_predictions), np.array(all_targets)

def train_segment2(model_seg1, model_seg2, dataloader, criterion, optimizer, device):
    """
    Trenuj model segmentu 2 z użyciem predykcji z segmentu 1.
    
    Returns:
        avg_loss: Średnia strata na epoce
        predictions: Lista predykcji dla analizy
    """
    model_seg1.eval()  
    model_seg2.train()
    total_loss = 0
    all_predictions = []
    all_targets = []
    
    for batch in dataloader:
        base_inputs = batch['base_input'].to(device)
        targets = batch['segment2_output'].to(device)
        
        with torch.no_grad():
            seg1_predictions = model_seg1(base_inputs)
        
        combined_inputs = torch.cat([base_inputs, seg1_predictions], dim=1)
        
        outputs = model_seg2(combined_inputs)
        loss = criterion(outputs, targets)
        
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model_seg2.parameters(), max_norm=1.0)
        optimizer.step()
        
        total_loss += loss.item()
        all_predictions.extend(outputs.detach().cpu().numpy())
        all_targets.extend(targets.detach().cpu().numpy())
    
    return total_loss / len(dataloader), np.array(all_predictions), np.array(all_targets)

def validate_both_segments(model_seg1, model_seg2, dataloader, criterion, device):
    """
    Waliduj oba segmenty jednocześnie.
    
    Returns:
        seg1_loss: Strata walidacyjna segmentu 1
        seg2_loss: Strata walidacyjna segmentu 2
        metrics: Słownik z metrykami
    """
    model_seg1.eval()
    model_seg2.eval()
    
    seg1_loss = 0
    seg2_loss = 0
    
    seg1_predictions = []
    seg1_targets = []
    seg2_predictions = []
    seg2_targets = []
    
    with torch.no_grad():
        for batch in dataloader:
            base_inputs = batch['base_input'].to(device)
            targets_seg1 = batch['segment1_output'].to(device)
            targets_seg2 = batch['segment2_output'].to(device)
            
            # Segment 1
            seg1_pred = model_seg1(base_inputs)
            seg1_loss += criterion(seg1_pred, targets_seg1).item()
            
            # Segment 2 
            combined_inputs = torch.cat([base_inputs, seg1_pred], dim=1)
            seg2_pred = model_seg2(combined_inputs)
            seg2_loss += criterion(seg2_pred, targets_seg2).item()
            
            seg1_predictions.extend(seg1_pred.cpu().numpy())
            seg1_targets.extend(targets_seg1.cpu().numpy())
            seg2_predictions.extend(seg2_pred.cpu().numpy())
            seg2_targets.extend(targets_seg2.cpu().numpy())
    
    seg1_predictions = np.array(seg1_predictions)
    seg1_targets = np.array(seg1_targets)
    seg2_predictions = np.array(seg2_predictions)
    seg2_targets = np.array(seg2_targets)
    
    metrics = {
        'seg1': {
            'mse': mean_squared_error(seg1_targets, seg1_predictions),
            'mae': mean_absolute_error(seg1_targets, seg1_predictions),
            'r2': r2_score(seg1_targets.flatten(), seg1_predictions.flatten())
        },
        'seg2': {
            'mse': mean_squared_error(seg2_targets, seg2_predictions),
            'mae': mean_absolute_error(seg2_targets, seg2_predictions),
            'r2': r2_score(seg2_targets.flatten(), seg2_predictions.flatten())
        }
    }
    
    return (seg1_loss / len(dataloader), seg2_loss / len(dataloader), 
            metrics, (seg1_predictions, seg1_targets, seg2_predictions, seg2_targets))

def analyze_errors(predictions, targets, scaler, segment_name, save_dir, show_plots=False):
    """
    Analiza błędów predykcji.
    """
    pred_denorm = scaler.inverse_transform(predictions)
    target_denorm = scaler.inverse_transform(targets)
    
    errors = pred_denorm - target_denorm
    abs_errors = np.abs(errors)
    
    print(f"\n{segment_name} - Statystyki błędów [stopnie]:")
    
    motor_names = ['M1', 'M3', 'M5'] if 'Segment 1' in segment_name else ['M2', 'M4', 'M6']
    
    for i, motor in enumerate(motor_names):
        print(f"  {motor}: MAE={abs_errors[:, i].mean():.2f}°, "
              f"STD={errors[:, i].std():.2f}°, "
              f"MAX={abs_errors[:, i].max():.2f}°")
    
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    
    for i, (ax, motor) in enumerate(zip(axes, motor_names)):
        ax.hist(errors[:, i], bins=50, alpha=0.7, color='blue', edgecolor='black')
        ax.axvline(x=0, color='red', linestyle='--', linewidth=2)
        ax.set_xlabel('Błąd [stopnie]')
        ax.set_ylabel('Liczba próbek')
        ax.set_title(f'{motor} - Rozkład błędów')
        ax.grid(True, alpha=0.3)
        
        stats_text = f'μ={errors[:, i].mean():.2f}°\n'
        stats_text += f'σ={errors[:, i].std():.2f}°\n'
        stats_text += f'MAE={abs_errors[:, i].mean():.2f}°'
        ax.text(0.02, 0.98, stats_text, transform=ax.transAxes,
                verticalalignment='top', bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
    
    plt.suptitle(f'{segment_name} - Analiza błędów predykcji')
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, f'{segment_name.lower().replace(" ", "_")}_error_distribution.png'))
    
    if show_plots:
        plt.show(block=False)
        plt.pause(0.1)
    else:
        plt.close()
    
    return errors, abs_errors

def create_correlation_matrix(model_seg1, model_seg2, test_loader, scalers, device, save_dir, show_plots=False):
    """
    Utwórz macierz korelacji między predykcjami a wartościami rzeczywistymi.
    """
    model_seg1.eval()
    model_seg2.eval()
    
    all_predictions = []
    all_targets = []
    
    with torch.no_grad():
        for batch in test_loader:
            base_inputs = batch['base_input'].to(device)
            
            # Predykcje
            seg1_pred = model_seg1(base_inputs)
            combined_inputs = torch.cat([base_inputs, seg1_pred], dim=1)
            seg2_pred = model_seg2(combined_inputs)
            
            # Łączenie predykcji
            full_pred = torch.zeros(base_inputs.size(0), 6)
            full_pred[:, [0, 2, 4]] = seg1_pred.cpu()
            full_pred[:, [1, 3, 5]] = seg2_pred.cpu()
            
            # Łączenie targetów
            full_target = torch.zeros(base_inputs.size(0), 6)
            full_target[:, [0, 2, 4]] = batch['segment1_output']
            full_target[:, [1, 3, 5]] = batch['segment2_output']
            
            all_predictions.extend(full_pred.numpy())
            all_targets.extend(full_target.numpy())
    
    all_predictions = np.array(all_predictions)
    all_targets = np.array(all_targets)
    
    pred_seg1 = scalers['segment1'].inverse_transform(all_predictions[:, [0, 2, 4]])
    pred_seg2 = scalers['segment2'].inverse_transform(all_predictions[:, [1, 3, 5]])
    target_seg1 = scalers['segment1'].inverse_transform(all_targets[:, [0, 2, 4]])
    target_seg2 = scalers['segment2'].inverse_transform(all_targets[:, [1, 3, 5]])
    
    fig, axes = plt.subplots(2, 3, figsize=(15, 10))
    
    motor_configs = [
        (pred_seg1[:, 0], target_seg1[:, 0], 'Motor 1', axes[0, 0]),
        (pred_seg1[:, 1], target_seg1[:, 1], 'Motor 3', axes[0, 1]),
        (pred_seg1[:, 2], target_seg1[:, 2], 'Motor 5', axes[0, 2]),
        (pred_seg2[:, 0], target_seg2[:, 0], 'Motor 2', axes[1, 0]),
        (pred_seg2[:, 1], target_seg2[:, 1], 'Motor 4', axes[1, 1]),
        (pred_seg2[:, 2], target_seg2[:, 2], 'Motor 6', axes[1, 2])
    ]
    
    for pred, target, title, ax in motor_configs:
        ax.scatter(target, pred, alpha=0.5, s=1)
        
        min_val = min(target.min(), pred.min())
        max_val = max(target.max(), pred.max())
        ax.plot([min_val, max_val], [min_val, max_val], 'r--', lw=2, label='Idealna')
        
        r2 = r2_score(target, pred)
        mae = mean_absolute_error(target, pred)
        
        ax.set_xlabel('Wartość rzeczywista [°]')
        ax.set_ylabel('Predykcja [°]')
        ax.set_title(f'{title}\nR²={r2:.4f}, MAE={mae:.2f}°')
        ax.grid(True, alpha=0.3)
        ax.legend()
        ax.set_aspect('equal', adjustable='box')
    
    plt.suptitle('Korelacja między predykcjami a wartościami rzeczywistymi')
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, 'correlation_matrix.png'))
    
    if show_plots:
        plt.show(block=False)
        plt.pause(0.1)
    else:
        plt.close()

def visualize_workspace_coverage(dataset, save_dir, show_plots=False):
    """
    Wizualizuj pokrycie przestrzeni roboczej przez dane treningowe.
    """
    positions_mm = dataset.base_inputs[:, :3] * 1000  
    
    fig = plt.figure(figsize=(15, 5))
    
    # Widok XY
    ax1 = fig.add_subplot(131)
    scatter1 = ax1.scatter(positions_mm[:, 0], positions_mm[:, 1], 
                          c=positions_mm[:, 2], cmap='viridis', s=1, alpha=0.5)
    ax1.set_xlabel('X [mm]')
    ax1.set_ylabel('Y [mm]')
    ax1.set_title('Widok XY')
    ax1.grid(True, alpha=0.3)
    ax1.set_aspect('equal')
    plt.colorbar(scatter1, ax=ax1, label='Z [mm]')
    
    # Widok XZ
    ax2 = fig.add_subplot(132)
    scatter2 = ax2.scatter(positions_mm[:, 0], positions_mm[:, 2], 
                          c=positions_mm[:, 1], cmap='plasma', s=1, alpha=0.5)
    ax2.set_xlabel('X [mm]')
    ax2.set_ylabel('Z [mm]')
    ax2.set_title('Widok XZ')
    ax2.grid(True, alpha=0.3)
    ax2.set_aspect('equal')
    plt.colorbar(scatter2, ax=ax2, label='Y [mm]')
    
    # Widok YZ
    ax3 = fig.add_subplot(133)
    scatter3 = ax3.scatter(positions_mm[:, 1], positions_mm[:, 2], 
                          c=positions_mm[:, 0], cmap='coolwarm', s=1, alpha=0.5)
    ax3.set_xlabel('Y [mm]')
    ax3.set_ylabel('Z [mm]')
    ax3.set_title('Widok YZ')
    ax3.grid(True, alpha=0.3)
    ax3.set_aspect('equal')
    plt.colorbar(scatter3, ax=ax3, label='X [mm]')
    
    plt.suptitle(f'Pokrycie przestrzeni roboczej - {len(positions_mm)} próbek')
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, 'workspace_coverage.png'))
    
    if show_plots:
        plt.show(block=False)
        plt.pause(0.1)
    else:
        plt.close()

def plot_training_curves(history, save_dir, show_plots=False):
    """
    Rysuj krzywe uczenia dla obu segmentów.
    """
    fig, axes = plt.subplots(2, 3, figsize=(18, 10))
    
    # Segment 1 - Loss
    axes[0, 0].plot(history['train_loss_seg1'], label='Train', alpha=0.7, linewidth=2)
    axes[0, 0].plot(history['val_loss_seg1'], label='Validation', alpha=0.7, linewidth=2)
    axes[0, 0].set_xlabel('Epoka')
    axes[0, 0].set_ylabel('MSE Loss')
    axes[0, 0].set_title('Segment 1 - Krzywa uczenia')
    axes[0, 0].legend()
    axes[0, 0].grid(True, alpha=0.3)
    axes[0, 0].set_yscale('log')
    
    # Segment 1 - Learning Rate
    axes[0, 1].plot(history['lr_seg1'], 'g-', linewidth=2)
    axes[0, 1].set_xlabel('Epoka')
    axes[0, 1].set_ylabel('Learning Rate')
    axes[0, 1].set_title('Segment 1 - Learning Rate')
    axes[0, 1].grid(True, alpha=0.3)
    axes[0, 1].set_yscale('log')
    
    # Segment 1 - R² Score
    axes[0, 2].plot(history['r2_seg1'], 'r-', linewidth=2)
    axes[0, 2].set_xlabel('Epoka')
    axes[0, 2].set_ylabel('R² Score')
    axes[0, 2].set_title('Segment 1 - R² Score')
    axes[0, 2].grid(True, alpha=0.3)
    axes[0, 2].set_ylim([0, 1])
    
    # Segment 2 - Loss
    axes[1, 0].plot(history['train_loss_seg2'], label='Train', alpha=0.7, linewidth=2)
    axes[1, 0].plot(history['val_loss_seg2'], label='Validation', alpha=0.7, linewidth=2)
    axes[1, 0].set_xlabel('Epoka')
    axes[1, 0].set_ylabel('MSE Loss')
    axes[1, 0].set_title('Segment 2 - Krzywa uczenia')
    axes[1, 0].legend()
    axes[1, 0].grid(True, alpha=0.3)
    axes[1, 0].set_yscale('log')
    
    # Segment 2 - Learning Rate
    axes[1, 1].plot(history['lr_seg2'], 'g-', linewidth=2)
    axes[1, 1].set_xlabel('Epoka')
    axes[1, 1].set_ylabel('Learning Rate')
    axes[1, 1].set_title('Segment 2 - Learning Rate')
    axes[1, 1].grid(True, alpha=0.3)
    axes[1, 1].set_yscale('log')
    
    # Segment 2 - R² Score
    axes[1, 2].plot(history['r2_seg2'], 'r-', linewidth=2)
    axes[1, 2].set_xlabel('Epoka')
    axes[1, 2].set_ylabel('R² Score')
    axes[1, 2].set_title('Segment 2 - R² Score')
    axes[1, 2].grid(True, alpha=0.3)
    axes[1, 2].set_ylim([0, 1])
    
    plt.suptitle('Metryki treningu dwusegmentowego systemu IK')
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, 'training_curves.png'))
    
    if show_plots:
        plt.show(block=False)
        plt.pause(0.1)
    else:
        plt.close()

def create_motor_command_distribution(dataset, save_dir, show_plots=False):
    """
    Wizualizuj rozkład komend silników.
    """
    fig, axes = plt.subplots(2, 3, figsize=(15, 10))
    
    # Segment 1
    for i, (ax, motor) in enumerate(zip(axes[0], ['Motor 1', 'Motor 3', 'Motor 5'])):
        data = dataset.segment1_outputs[:, i]
        ax.hist(data, bins=50, alpha=0.7, color='blue', edgecolor='black')
        ax.set_xlabel('Komenda [°]')
        ax.set_ylabel('Liczba próbek')
        ax.set_title(f'{motor} (Segment 1)')
        ax.grid(True, alpha=0.3)
        
        # Statystyki
        stats_text = f'μ={data.mean():.1f}°\n'
        stats_text += f'σ={data.std():.1f}°\n'
        stats_text += f'min={data.min():.1f}°\n'
        stats_text += f'max={data.max():.1f}°'
        ax.text(0.02, 0.98, stats_text, transform=ax.transAxes,
                verticalalignment='top', bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
    
    # Segment 2
    for i, (ax, motor) in enumerate(zip(axes[1], ['Motor 2', 'Motor 4', 'Motor 6'])):
        data = dataset.segment2_outputs[:, i]
        ax.hist(data, bins=50, alpha=0.7, color='green', edgecolor='black')
        ax.set_xlabel('Komenda [°]')
        ax.set_ylabel('Liczba próbek')
        ax.set_title(f'{motor} (Segment 2)')
        ax.grid(True, alpha=0.3)
        
        # Statystyki
        stats_text = f'μ={data.mean():.1f}°\n'
        stats_text += f'σ={data.std():.1f}°\n'
        stats_text += f'min={data.min():.1f}°\n'
        stats_text += f'max={data.max():.1f}°'
        ax.text(0.02, 0.98, stats_text, transform=ax.transAxes,
                verticalalignment='top', bbox=dict(boxstyle='round', facecolor='lightgreen', alpha=0.5))
    
    plt.suptitle('Rozkład komend silników w danych treningowych')
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, 'motor_command_distribution.png'))
    
    if show_plots:
        plt.show(block=False)
        plt.pause(0.1)
    else:
        plt.close()
def train_dual_segment_model():
    """
    Główna funkcja treningowa dla dwusegmentowego systemu IK.
    """
    cfg = Config()
    set_seed(cfg.SEED)
    
    MODEL_DIR = cfg.MODEL_DIR 
    
    device = torch.device('cuda' if cfg.USE_CUDA else 'cpu')
    print(f"{'='*60}")
    print(f"DWUSEGMENTOWY SYSTEM KINEMATYKI ODWROTNEJ")
    print(f"{'='*60}")
    print(f"Urządzenie: {device}")
    print(f"PyTorch: {torch.__version__}")
    
    os.makedirs(MODEL_DIR, exist_ok=True)
    print(f"Folder modelu: {MODEL_DIR}")
    
    config_dict = {
        'data_file': cfg.DATA_FILE,
        'batch_size': cfg.BATCH_SIZE,
        'learning_rates': {
            'segment1': cfg.LEARNING_RATE_SEG1,
            'segment2': cfg.LEARNING_RATE_SEG2
        },
        'num_epochs': cfg.NUM_EPOCHS,
        'train_split': cfg.TRAIN_SPLIT,
        'validation_split': cfg.VALIDATION_SPLIT,
        'hidden_dims': {
            'segment1': cfg.HIDDEN_DIMS_SEGMENT1,
            'segment2': cfg.HIDDEN_DIMS_SEGMENT2
        },
        'dropout_rate': cfg.DROPOUT_RATE,
        'weight_decay': cfg.WEIGHT_DECAY,
        'use_orientation': cfg.USE_ORIENTATION_DATA,
        'motor_limits': [cfg.MIN_MOTOR_POSITION, cfg.MAX_MOTOR_POSITION],
        'workspace_bounds': {
            'x': cfg.X_BOUNDS,
            'y': cfg.Y_BOUNDS,
            'z': cfg.Z_BOUNDS
        },
        'timestamp': datetime.now().isoformat()
    }
    
    config_path = os.path.join(MODEL_DIR, 'config.json')
    with open(config_path, 'w') as f:
        json.dump(config_dict, f, indent=2)
    
    print(f"\n{'='*60}")
    print("PRZYGOTOWANIE DANYCH")
    print(f"{'='*60}")
    
    dataset = DualSegmentDataset(cfg.DATA_FILE, use_orientation=cfg.USE_ORIENTATION_DATA)
    
    visualize_workspace_coverage(dataset, MODEL_DIR)
    
    create_motor_command_distribution(dataset, MODEL_DIR)
    

    scalers = dataset.get_scalers()
    joblib.dump(scalers['input'], os.path.join(MODEL_DIR, 'x_scaler_segment1.joblib'))
    joblib.dump(scalers['segment1'], os.path.join(MODEL_DIR, 'y_scaler_segment1.joblib'))
    joblib.dump(scalers['input'], os.path.join(MODEL_DIR, 'x_scaler_segment2.joblib'))
    joblib.dump(scalers['segment2'], os.path.join(MODEL_DIR, 'y_scaler_segment2.joblib'))
    
    train_size = int(cfg.TRAIN_SPLIT * len(dataset))
    val_size = int(cfg.VALIDATION_SPLIT * len(dataset))
    test_size = len(dataset) - train_size - val_size
    
    train_dataset, val_dataset, test_dataset = random_split(
        dataset, [train_size, val_size, test_size]
    )
    
    train_loader = DataLoader(train_dataset, batch_size=cfg.BATCH_SIZE, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_dataset, batch_size=cfg.BATCH_SIZE, shuffle=False, num_workers=0)
    test_loader = DataLoader(test_dataset, batch_size=cfg.BATCH_SIZE, shuffle=False, num_workers=0)
    
    print(f"\nPodział danych:")
    print(f"  Train: {train_size} próbek ({cfg.TRAIN_SPLIT*100:.0f}%)")
    print(f"  Val:   {val_size} próbek ({cfg.VALIDATION_SPLIT*100:.0f}%)")
    print(f"  Test:  {test_size} próbek ({(1-cfg.TRAIN_SPLIT-cfg.VALIDATION_SPLIT)*100:.0f}%)")
    
    print(f"\n{'='*60}")
    print("ARCHITEKTURA SIECI")
    print(f"{'='*60}")
    
    input_size = 7 if cfg.USE_ORIENTATION_DATA else 3
    
    # Model dla segmentu 1
    model_segment1 = SegmentIKNet(
        input_size=input_size,
        output_size=3,
        hidden_dims=cfg.HIDDEN_DIMS_SEGMENT1,
        dropout_rate=cfg.DROPOUT_RATE
    ).to(device)
    
    # Model dla segmentu 2
    model_segment2 = SegmentIKNet(
        input_size=input_size + 3,
        output_size=3,
        hidden_dims=cfg.HIDDEN_DIMS_SEGMENT2,
        dropout_rate=cfg.DROPOUT_RATE
    ).to(device)
    
    print(f"\nSegment 1 (silniki 1, 3, 5):")
    print(f"  Wejście: {input_size} neuronów")
    print(f"  Architektura: {input_size} → {' → '.join(map(str, cfg.HIDDEN_DIMS_SEGMENT1))} → 3")
    print(f"  Parametry: {model_segment1.count_parameters():,}")
    
    print(f"\nSegment 2 (silniki 2, 4, 6):")
    print(f"  Wejście: {input_size + 3} neuronów (pozycja/orientacja + komendy seg1)")
    print(f"  Architektura: {input_size + 3} → {' → '.join(map(str, cfg.HIDDEN_DIMS_SEGMENT2))} → 3")
    print(f"  Parametry: {model_segment2.count_parameters():,}")
    
    print(f"\nŁączna liczba parametrów: {model_segment1.count_parameters() + model_segment2.count_parameters():,}")
    
    criterion = nn.MSELoss()
    
    optimizer_seg1 = optim.AdamW(
        model_segment1.parameters(),
        lr=cfg.LEARNING_RATE_SEG1,
        weight_decay=cfg.WEIGHT_DECAY
    )
    
    optimizer_seg2 = optim.AdamW(
        model_segment2.parameters(),
        lr=cfg.LEARNING_RATE_SEG2,
        weight_decay=cfg.WEIGHT_DECAY
    )
    
    scheduler_seg1 = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer_seg1, mode='min', factor=cfg.LR_REDUCTION_FACTOR,
        patience=cfg.LR_REDUCTION_PATIENCE, min_lr=cfg.MIN_LR
    )
    
    scheduler_seg2 = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer_seg2, mode='min', factor=cfg.LR_REDUCTION_FACTOR,
        patience=cfg.LR_REDUCTION_PATIENCE, min_lr=cfg.MIN_LR
    )
    
    history = {
        'train_loss_seg1': [], 'val_loss_seg1': [], 'r2_seg1': [], 'lr_seg1': [],
        'train_loss_seg2': [], 'val_loss_seg2': [], 'r2_seg2': [], 'lr_seg2': []
    }
    
    print(f"\n{'='*60}")
    print("FAZA 1: TRENING SEGMENTU 1")
    print(f"{'='*60}")
    
    best_val_loss_seg1 = float('inf')
    patience_counter = 0
    
    for epoch in range(cfg.NUM_EPOCHS // 2):
        train_loss, _, _ = train_segment1(model_segment1, train_loader, criterion, optimizer_seg1, device)
        
        val_loss_seg1, val_loss_seg2, metrics, _ = validate_both_segments(
            model_segment1, model_segment2, val_loader, criterion, device
        )
        
        history['train_loss_seg1'].append(train_loss)
        history['val_loss_seg1'].append(val_loss_seg1)
        history['r2_seg1'].append(metrics['seg1']['r2'])
        history['lr_seg1'].append(optimizer_seg1.param_groups[0]['lr'])
        
        scheduler_seg1.step(val_loss_seg1)
        
        # Early stopping
        if val_loss_seg1 < best_val_loss_seg1:
            best_val_loss_seg1 = val_loss_seg1
            torch.save({
                'epoch': epoch,
                'model_state_dict': model_segment1.state_dict(),
                'optimizer_state_dict': optimizer_seg1.state_dict(),
                'loss': val_loss_seg1,
                'metrics': metrics['seg1']
            }, os.path.join(MODEL_DIR, 'best_model_segment1.pth'))
            patience_counter = 0
        else:
            patience_counter += 1
        
        if (epoch + 1) % 10 == 0 or patience_counter == 0:
            print(f"Epoka {epoch+1:3d}/{cfg.NUM_EPOCHS//2} | "
                  f"Train: {train_loss:.6f} | Val: {val_loss_seg1:.6f} | "
                  f"R²: {metrics['seg1']['r2']:.4f} | "
                  f"LR: {optimizer_seg1.param_groups[0]['lr']:.2e} | "
                  f"{' BEST' if patience_counter == 0 else f'Wait: {patience_counter}'}")
        
        if patience_counter >= cfg.EARLY_STOPPING_PATIENCE:
            print(f"Early stopping po {epoch+1} epokach")
            break
    
    print(f"\n{'='*60}")
    print("FAZA 2: TRENING SEGMENTU 2")
    print(f"{'='*60}")
    
    checkpoint = torch.load(os.path.join(MODEL_DIR, 'best_model_segment1.pth'))
    model_segment1.load_state_dict(checkpoint['model_state_dict'])
    model_segment1.eval()
    
    best_val_loss_seg2 = float('inf')
    patience_counter = 0
    
    for epoch in range(cfg.NUM_EPOCHS // 2):
        train_loss, _, _ = train_segment2(
            model_segment1, model_segment2, train_loader, 
            criterion, optimizer_seg2, device
        )
        
        val_loss_seg1, val_loss_seg2, metrics, _ = validate_both_segments(
            model_segment1, model_segment2, val_loader, criterion, device
        )
        
        history['train_loss_seg2'].append(train_loss)
        history['val_loss_seg2'].append(val_loss_seg2)
        history['r2_seg2'].append(metrics['seg2']['r2'])
        history['lr_seg2'].append(optimizer_seg2.param_groups[0]['lr'])
        
        scheduler_seg2.step(val_loss_seg2)
        
        if val_loss_seg2 < best_val_loss_seg2:
            best_val_loss_seg2 = val_loss_seg2
            torch.save({
                'epoch': epoch,
                'model_state_dict': model_segment2.state_dict(),
                'optimizer_state_dict': optimizer_seg2.state_dict(),
                'loss': val_loss_seg2,
                'metrics': metrics['seg2']
            }, os.path.join(MODEL_DIR, 'best_model_segment2.pth'))
            patience_counter = 0
        else:
            patience_counter += 1
        
        if (epoch + 1) % 10 == 0 or patience_counter == 0:
            print(f"Epoka {epoch+1:3d}/{cfg.NUM_EPOCHS//2} | "
                  f"Train: {train_loss:.6f} | Val: {val_loss_seg2:.6f} | "
                  f"R²: {metrics['seg2']['r2']:.4f} | "
                  f"LR: {optimizer_seg2.param_groups[0]['lr']:.2e} | "
                  f"{'BEST' if patience_counter == 0 else f'Wait: {patience_counter}'}")
        
        if patience_counter >= cfg.EARLY_STOPPING_PATIENCE:
            print(f"Early stopping po {epoch+1} epokach")
            break
    
    print(f"\n{'='*60}")
    print("EWALUACJA NA ZBIORZE TESTOWYM")
    print(f"{'='*60}")
    
    model_segment1.load_state_dict(
        torch.load(os.path.join(MODEL_DIR, 'best_model_segment1.pth'))['model_state_dict']
    )
    model_segment2.load_state_dict(
        torch.load(os.path.join(MODEL_DIR, 'best_model_segment2.pth'))['model_state_dict']
    )
    
    test_loss_seg1, test_loss_seg2, test_metrics, predictions = validate_both_segments(
        model_segment1, model_segment2, test_loader, criterion, device
    )
    
    print(f"\nWyniki na zbiorze testowym:")
    print(f"  Segment 1:")
    print(f"    MSE:  {test_metrics['seg1']['mse']:.6f}")
    print(f"    MAE:  {test_metrics['seg1']['mae']:.6f}")
    print(f"    R²:   {test_metrics['seg1']['r2']:.4f}")
    print(f"  Segment 2:")
    print(f"    MSE:  {test_metrics['seg2']['mse']:.6f}")
    print(f"    MAE:  {test_metrics['seg2']['mae']:.6f}")
    print(f"    R²:   {test_metrics['seg2']['r2']:.4f}")
    
    print(f"\n{'='*60}")
    print("ANALIZA BŁĘDÓW")
    print(f"{'='*60}")
    
    seg1_pred, seg1_target, seg2_pred, seg2_target = predictions
    
    analyze_errors(seg1_pred, seg1_target, scalers['segment1'], 'Segment 1', MODEL_DIR)
    analyze_errors(seg2_pred, seg2_target, scalers['segment2'], 'Segment 2', MODEL_DIR)
    
    
    # Krzywe uczenia
    plot_training_curves(history, MODEL_DIR)
    
    # Macierz korelacji
    create_correlation_matrix(model_segment1, model_segment2, test_loader, scalers, device, MODEL_DIR)
    
    results = {
        'config': config_dict,
        'final_metrics': {
            'test': test_metrics,
            'best_val_seg1': best_val_loss_seg1,
            'best_val_seg2': best_val_loss_seg2
        },
        'history_length': {
            'seg1_epochs': len(history['train_loss_seg1']),
            'seg2_epochs': len(history['train_loss_seg2'])
        }
    }
    
    with open(os.path.join(MODEL_DIR, 'results.json'), 'w') as f:
        json.dump(results, f, indent=2)
    
    history_df = pd.DataFrame({
        'train_loss_seg1': history['train_loss_seg1'] + [None]*len(history['train_loss_seg2']),
        'val_loss_seg1': history['val_loss_seg1'] + [None]*len(history['val_loss_seg2']),
        'r2_seg1': history['r2_seg1'] + [None]*len(history['r2_seg2']),
        'lr_seg1': history['lr_seg1'] + [None]*len(history['lr_seg2']),
        'train_loss_seg2': [None]*len(history['train_loss_seg1']) + history['train_loss_seg2'],
        'val_loss_seg2': [None]*len(history['val_loss_seg1']) + history['val_loss_seg2'],
        'r2_seg2': [None]*len(history['r2_seg1']) + history['r2_seg2'],
        'lr_seg2': [None]*len(history['lr_seg1']) + history['lr_seg2']
    })
    history_df.to_csv(os.path.join(MODEL_DIR, 'training_history.csv'), index=False)
    
    print(f"\n{'='*60}")
    print("PODSUMOWANIE")
    print(f"{'='*60}")
    print(f"✓ Modele zapisane w: {MODEL_DIR}")
    print(f"✓ Najlepszy model segmentu 1: R²={test_metrics['seg1']['r2']:.4f}")
    print(f"✓ Najlepszy model segmentu 2: R²={test_metrics['seg2']['r2']:.4f}")
    print(f"✓ Wygenerowano {len(os.listdir(MODEL_DIR))} plików")
    
    return model_segment1, model_segment2, scalers, test_metrics

class DualSegmentPredictor:
    """
    Klasa do łatwego użycia wytrenowanych modeli w aplikacji.
    """
    
    def __init__(self, model_dir):
        self.model_dir = model_dir
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        
        with open(os.path.join(model_dir, 'config.json'), 'r') as f:
            self.config = json.load(f)
        
        self.scaler_x_A = joblib.load(os.path.join(model_dir, 'x_scaler_segment1.joblib'))
        self.scaler_y_A = joblib.load(os.path.join(model_dir, 'y_scaler_segment1.joblib'))
        self.scaler_x_B = joblib.load(os.path.join(model_dir, 'x_scaler_segment2.joblib'))
        self.scaler_y_B = joblib.load(os.path.join(model_dir, 'y_scaler_segment2.joblib'))
        
        input_size = 7 if self.config['use_orientation'] else 3
        
        self.model_segment1 = SegmentIKNet(
            input_size=input_size,
            output_size=3,
            hidden_dims=self.config['hidden_dims']['segment1'],
            dropout_rate=0
        ).to(self.device)
        
        self.model_segment2 = SegmentIKNet(
            input_size=input_size + 3,
            output_size=3,
            hidden_dims=self.config['hidden_dims']['segment2'],
            dropout_rate=0
        ).to(self.device)
        
        checkpoint_seg1 = torch.load(
            os.path.join(model_dir, 'best_model_segment1.pth'),
            map_location=self.device
        )
        checkpoint_seg2 = torch.load(
            os.path.join(model_dir, 'best_model_segment2.pth'),
            map_location=self.device
        )
        
        self.model_segment1.load_state_dict(checkpoint_seg1['model_state_dict'])
        self.model_segment2.load_state_dict(checkpoint_seg2['model_state_dict'])
        
        self.model_segment1.eval()
        self.model_segment2.eval()
        
        print(f"Predyktor załadowany z: {model_dir}")
        print(f"  Segment 1 R²: {checkpoint_seg1['metrics']['r2']:.4f}")
        print(f"  Segment 2 R²: {checkpoint_seg2['metrics']['r2']:.4f}")
    
    def predict(self, position_mm, orientation_quat=None):
        """
        Przewiduj komendy wszystkich 6 silników.
        
        Args:
            position_mm: [x, y, z] w milimetrach
            orientation_quat: [x, y, z, w] kwaternion (opcjonalnie)
        
        Returns:
            numpy array: [motor1, motor2, motor3, motor4, motor5, motor6] w stopniach
        """
        position_m = np.array(position_mm) / 1000.0
        
        x_vision = position_m[0]
        y_vision = position_m[1]
        z_vision = position_m[2]
        
        position_m_transformed = np.array([x_vision, -z_vision, y_vision])
        
        if orientation_quat is not None and self.config['use_orientation']:
            input_features = np.concatenate([position_m_transformed, orientation_quat])
        else:
            input_features = position_m_transformed
        
        input_norm = self.scaler_x_A.transform([input_features])
        input_tensor = torch.FloatTensor(input_norm).to(self.device)
        
        with torch.no_grad():
            # Segment 1 predykcja
            seg1_norm = self.model_segment1(input_tensor)
            seg1_raw = self.scaler_y_A.inverse_transform(seg1_norm.cpu().numpy())[0]
            
            # Segment 2 predykcja
            combined_input = torch.cat([input_tensor, seg1_norm], dim=1)
            seg2_norm = self.model_segment2(combined_input)
            seg2_raw = self.scaler_y_B.inverse_transform(seg2_norm.cpu().numpy())[0]
        
        full_commands = np.zeros(6)
        full_commands[0] = seg1_raw[0]  # motor1
        full_commands[2] = seg1_raw[1]  # motor3
        full_commands[4] = seg1_raw[2]  # motor5
        full_commands[1] = seg2_raw[0]  # motor2
        full_commands[3] = seg2_raw[1]  # motor4
        full_commands[5] = seg2_raw[2]  # motor6
        
        full_commands = np.clip(full_commands, 
                               self.config['motor_limits'][0], 
                               self.config['motor_limits'][1])
        
        return full_commands
    
    def predict_batch(self, positions_mm, orientations_quat=None):
        """
        Przewiduj komendy dla wielu pozycji jednocześnie.
        
        Args:
            positions_mm: Array of shape (N, 3) w milimetrach
            orientations_quat: Array of shape (N, 4) (opcjonalnie)
        
        Returns:
            Array of shape (N, 6) z komendami silników
        """
        results = []
        for i in range(len(positions_mm)):
            ori = orientations_quat[i] if orientations_quat is not None else None
            results.append(self.predict(positions_mm[i], ori))
        return np.array(results)


def test_trained_model(model_dir=None):
    """
    Testuj wytrenowany model na przykładowych pozycjach.
    """
    if model_dir is None:
        base_dir = 'trained_models'
        if not os.path.exists(base_dir):
            raise FileNotFoundError(f"Brak folderu {base_dir}")
        
        model_dirs = [d for d in os.listdir(base_dir) 
                     if os.path.isdir(os.path.join(base_dir, d))]
        
        if not model_dirs:
            raise FileNotFoundError("Brak wytrenowanych modeli")
        
        model_dirs.sort(reverse=True)
        model_dir = os.path.join(base_dir, model_dirs[0])
    
    print(f"\n{'='*60}")
    print("TESTOWANIE MODELU")
    print(f"{'='*60}")
    
    predictor = DualSegmentPredictor(model_dir)
    
    test_positions = [
        ([-90, 0, -120], "Pozycja HOME"),
        ([-100, 50, -150], "Przesunięcie w Y+"),
        ([-80, -50, -100], "Przesunięcie w Y-"),
        ([-120, 0, -180], "Daleko od bazy"),
        ([-60, 30, -90], "Blisko bazy"),
    ]
    
    print("\nPrzykładowe predykcje:")
    print("-" * 60)
    
    for pos_mm, desc in test_positions:
        motors = predictor.predict(pos_mm)
        
        print(f"\n{desc}")
        print(f"  Pozycja [mm]: X={pos_mm[0]:6.1f}, Y={pos_mm[1]:6.1f}, Z={pos_mm[2]:6.1f}")
        print(f"  Segment 1: M1={motors[0]:6.1f}° M3={motors[2]:6.1f}° M5={motors[4]:6.1f}°")
        print(f"  Segment 2: M2={motors[1]:6.1f}° M4={motors[3]:6.1f}° M6={motors[5]:6.1f}°")
        
        # Sprawdź czy w limitach
        if np.all(motors >= -140) and np.all(motors <= 0):
            print(f"  Status:  W zakresie")
        else:
            print(f"  Status:  Poza zakresem!")


if __name__ == "__main__":
    import sys
    
    if len(sys.argv) > 1:
        if sys.argv[1] == 'test':
            model_dir = sys.argv[2] if len(sys.argv) > 2 else None
            test_trained_model(model_dir)
        elif sys.argv[1] == 'analyze':
            cfg = Config()
            dataset = DualSegmentDataset(cfg.DATA_FILE, use_orientation=cfg.USE_ORIENTATION_DATA)
            os.makedirs('analysis_output', exist_ok=True)
            visualize_workspace_coverage(dataset, 'analysis_output')
            create_motor_command_distribution(dataset, 'analysis_output')
            print("Analiza zakończona. Wykresy zapisane w folderze 'analysis_output'")
    else:
        print("\n" + "="*60)
        print(" ROZPOCZYNANIE TRENINGU DWUSEGMENTOWEGO SYSTEMU IK")
        print("="*60 + "\n")
        
        model_seg1, model_seg2, scalers, metrics = train_dual_segment_model()
        
        print("\n" + "="*60)
        print(" TRENING ZAKOŃCZONY POMYŚLNIE")
        print("="*60)
        
        test_trained_model()
        
        print("\n" + "="*60)
        print(" INSTRUKCJA UŻYCIA W KODZIE")
        print("="*60)
        print("\nfrom train_dual_segment_ik import DualSegmentPredictor")
        print("predictor = DualSegmentPredictor('trained_models/run_YYYY-MM-DD_HH-MM-SS')")
        print("motors = predictor.predict([x_mm, y_mm, z_mm])  # Pozycja w mm")
        print("print(motors)  # Komendy dla 6 silników w stopniach")