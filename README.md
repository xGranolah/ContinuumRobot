# Continuum Robot - Neural Network Control System

Zaawansowany system sterowania robotem continuum wykorzystujący sieci neuronowe do rozwiązywania odwrotnej kinematyki, wraz z systemem wizyjnym opartym na ArUco i filtrem Kalmana.

![Robot w działaniu](img/dzialanie_robota.mp4)

<p align="center">
  <img src="img/model_CAD.png" alt="Model CAD robota" width="45%">
</p>

## Spis treści

- [Opis projektu](#opis-projektu)
- [Architektura systemu](#architektura-systemu)
- [Wymagania](#wymagania)
- [Instalacja](#instalacja)
- [Struktura projektu](#struktura-projektu)
- [Użycie](#użycie)
- [Kalibracja i przygotowanie](#kalibracja-i-przygotowanie)
- [System wizyjny](#system-wizyjny)
- [Trening modelu](#trening-modelu)
- [Testowanie](#testowanie)
- [Dokumentacja techniczna](#dokumentacja-techniczna)

## Opis projektu

System sterowania robotem continuum składającym się z:
- **Sieci neuronowej** do rozwiązywania odwrotnej kinematyki (6 stopni swobody)
- **Systemu wizyjnego** opartego na markerach ArUco z tablicą ChArUco
- **Filtra Kalmana 3D** do wygładzania pomiarów pozycji
- **Automatycznego systemu zbierania danych** treningowych
- **Kompleksowego systemu testowania** dokładności, powtarzalności i histerezy
- **Systemu wizualizacji** wyników gotowych do publikacji naukowych

## Architektura systemu

![Schemat blokowy układu sterowania](img/schemat_blokowy_ukladu_sterowania.png)
<p align="center">
  <img src="img/elektronika.png" alt="Elektronika" width="45%">
</p>

### Robot
- 3 segmenty continuum
- 6 silników krokowych (po 2 na segment)
- Sterowanie przez ESP32 z komunikacją WebSocket
- Zakres pracy: ~250mm w osi Z, ~150mm w osiach X/Y

### Model sieci neuronowej
- Architektura: 2-segmentowa sieć MLP
  - Segment 1: 3 -> [512, 256, 128, 64] -> 3 (silniki 1,2,3)
  - Segment 2: 6 -> [512, 256, 128, 64] -> 3 (silniki 4,5,6)
- Funkcje aktywacji: LeakyReLU, BatchNorm
- Optymalizator: AdamW z Cosine Annealing
- Regularyzacja: Dropout, Weight Decay

### System wizyjny
- Kamera: 1920x1080 (DroidCam lub USB)
- Tablica ChArUco: 5x7 kwadratów (35mm x 35mm)
- Marker końcówki: ArUco 6x6 (ID=50, 20mm x 20mm)
- Filtr Kalmana: 6 stanów (pozycja + prędkość)
- Dokładność pomiaru: <1mm (std)

## Wymagania

### Sprzętowe
- Robot continuum z 6 silnikami krokowymi
- ESP32-S3 z serwerem WebSocket
- Kamera USB lub DroidCam (min 1920x1080)
- Tablica ChArUco i marker ArUco (do wydrukowania)

### Programowe
```
Python >= 3.8
PyTorch >= 2.0
OpenCV >= 4.8 (z modułem ArUco)
NumPy >= 1.24
Pandas >= 2.0
Matplotlib >= 3.7
Seaborn >= 0.12
scikit-learn >= 1.3
websockets >= 11.0
reportlab >= 4.0 (do generowania PDF)
```

## Instalacja

1. Klonuj repozytorium:
```bash
git clone https://github.com/xGranolah/ContinuumRobot.git
cd ContinuumRobot
```

2. Zainstaluj zależności:
```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118
pip install opencv-contrib-python numpy pandas matplotlib seaborn scikit-learn websockets reportlab pillow scipy
```

3. Skonfiguruj parametry w `Config`:
```python
# W data_collector.py lub testModel.py
ROBOT_IP = "192.168.1.168"  # IP twojego ESP32
CAMERA_URL = 0              # 0 dla USB, URL dla DroidCam
```

## Struktura projektu

```
ContinuumRobot/
├── aruco/
│   ├── calib.py                 # Kalibracja kamery
│   ├── charucogenerator.py      # Generator tablicy ChArUco (PDF)
│   └── markergen.py             # Generator markerów ArUco (PDF)
├── python/
│   ├── IKTraining.py            # Trening sieci neuronowej
│   ├── testModel.py             # Główny system sterowania z WebSocket
│   ├── data_collector.py        # Automatyczne zbieranie danych
│   ├── kalman_filter_vision.py  # Filtr Kalmana 3D
│   ├── fast_kalman_vision.py    # Zoptymalizowana wersja filtra
│   ├── robot_testing.py         # Testy dokładności i powtarzalności
│   └── visualization_system.py  # System wizualizacji wyników
├── Robot Model/                 # Model CAD robota
├── src/                         # Kod ESP32 (Arduino/PlatformIO)
└── README.md
```

## Użycie

### 1. Przygotowanie markerów

Wygeneruj tablicę ChArUco i marker końcówki:

```bash
cd aruco
python charucogenerator.py  # Generuje charuco_board_A4.pdf
python markergen.py          # Generuje marker_50_20mm.pdf
```

Wydrukuj pliki w skali 100% i zamontuj na robocie.

### 2. Kalibracja kamery

```bash
python calib.py
```

Postępuj zgodnie z instrukcjami:
- Naciśnij 'c' aby zapisać klatkę (minimum 10-15 klatek z różnych kątów)
- Naciśnij 'q' aby zakończyć i obliczyć kalibrację

Wygenerowane pliki: `droidcam_camera_matrixchA_1920x1080.npy`, `droidcam_dist_coeffschA_1920x1080.npy`

### 3. Zbieranie danych treningowych

```bash
cd ../python
python data_collector.py
```

System automatycznie:
- Połączy się z robotem przez WebSocket
- Wykona ruchy w przestrzeni roboczej
- Zmierzy pozycje za pomocą kamery
- Zapisze dane do CSV

Zbierz co najmniej 3000-5000 próbek dla dobrego treningu.

### 4. Trening sieci neuronowej

```bash
python IKTraining.py
```

Wyniki treningu zostaną zapisane w `trained_models/run_TIMESTAMP/`:
- `best_model.pth` - najlepszy model
- `scaler_x.pkl`, `scaler_y.pkl` - skalery
- `training_history.json` - historia treningu
- Wykresy treningu (loss, R2, etc.)

### 5. Testowanie i sterowanie

```bash
python testModel.py
```

Menu interaktywne:
```
1 - Połącz/Rozłącz z robotem
2 - Przejdź do pozycji (X, Y, Z)
3 - Zmierz aktualną pozycję (z Kalmanem)
4 - Test powtarzalności (N powtórzeń)
5 - Test histerezy
6 - Generuj wykresy
0 - Wyjście
```

## Kalibracja i przygotowanie

### Parametry tablicy ChArUco
```python
SQUARES_X = 5
SQUARES_Y = 7
SQUARE_LENGTH = 0.035  # 35mm
MARKER_LENGTH = 0.0175 # 17.5mm
ARUCO_DICT = DICT_6X6_250
```

### Parametry markera końcówki
```python
MARKER_ID = 50
PHYSICAL_SIZE_MM = 20.0
ARUCO_DICT = DICT_6X6_250
```

### Układ współrzędnych
- Początek: środek tablicy ChArUco
- Oś Z: w górę (prostopadle do tablicy)
- Osie X, Y: w płaszczyźnie tablicy

## System wizyjny

### VisionMeasurementSystem
Podstawowy system pomiaru:
```python
vision = VisionMeasurementSystem()
position_mm = vision.measure_position(measurement_time=2.0)
```

### EnhancedVisionMeasurement (z Kalmanem)
Zaawansowany system z filtrowaniem:
```python
vision = EnhancedVisionMeasurement(use_kalman=True)
result = vision.measure_with_kalman(measurement_time=3.0, show_preview=True)

print(f"Pozycja: {result.position_mm}")
print(f"Niepewność: {result.uncertainty_mm:.2f} mm")
```

![Podgląd systemu wizyjnego](img/podglad_live.png)
*Przykładowy widok systemu wizyjnego z detekcją markerów ArUco i tablicy ChArUco*

### Parametry filtra Kalmana
```python
dt = 0.1                     # Krok czasowy
process_noise = 1.0e-3       # Szum procesu
measurement_noise = 1.0e-2   # Szum pomiaru
```

## Trening modelu

### Hiperparametry
```python
BATCH_SIZE = 128
LEARNING_RATE_SEG1 = 0.0015
LEARNING_RATE_SEG2 = 0.0012
NUM_EPOCHS = 800
TRAIN_SPLIT = 0.85
DROPOUT_RATE = 0.1
WEIGHT_DECAY = 1e-4
```

### Metryki treningu
- Mean Squared Error (MSE)
- Mean Absolute Error (MAE)
- R² Score
- Max Error

### Augmentacja danych
- Gaussian noise (σ = 0.001m)
- Small shifts (±0.002m)
- Validation set: 15% danych

## Testowanie

### Test powtarzalności
Mierzy powtarzalność pozycjonowania w N punktach:
```python
suite = RobotTestSuite(predictor, cmd_queue, vision)
suite.test_repeatability(
    num_positions=5,
    repetitions=10,
    measurement_time=2.0
)
```

Wyniki:
- Średnie odchylenie standardowe pozycji
- Maksymalny błąd pozycjonowania
- Rozrzut według osi (X, Y, Z)

### Test histerezy
Sprawdza różnicę pozycji przy podejściu z różnych kierunków:
```python
suite.test_hysteresis(
    num_positions=5,
    measurement_time=2.0
)
```

### Test dryfu
Monitoruje stabilność pozycji w czasie:
```python
suite.test_drift(
    target_position=[100, 50, 200],
    duration_minutes=10,
    measurement_interval=30
)
```

## Wizualizacja wyników

### System wizualizacji naukowych
```python
from visualization_system import ScientificVisualizationSystem

viz = ScientificVisualizationSystem(output_dir='wykresy_praca')
viz.load_training_data('nn_robot_data_final_grid2.csv')
viz.generate_all_plots(test_results)
```

Generowane wykresy:
1. Przestrzeń robocza 3D
2. Projekcje XY, XZ, YZ
3. Rozkłady komend silników
4. Macierz korelacji
5. Mapy ciepła dokładności
6. Analiza powtarzalności
7. Analiza dryfu
8. Analiza histerezy

Format wyjściowy: PNG (300 DPI) + PDF

## Dokumentacja techniczna

### Protokół komunikacji WebSocket

Wysyłanie komend do robota:
```json
{
    "motor1": 150,
    "motor2": 100,
    "motor3": 150,
    "motor4": 50,
    "motor5": 50,
    "motor6": 50
}
```

Odpowiedź robota:
```json
{
    "status": "success",
    "positions": [150, 100, 150, 50, 50, 50]
}
```

### Zakres silników
- Motor 1, 3, 5: 0° do 180° (duże koła, 60mm)
- Motor 2, 4, 6: 0° do 120° (małe koła, 40mm)
- Przelożenie: 60/40 = 1.5

### Struktura danych CSV
```csv
motor1_cmd,motor2_cmd,motor3_cmd,motor4_cmd,motor5_cmd,motor6_cmd,eff_pos_x,eff_pos_y,eff_pos_z
90.0,60.0,90.0,60.0,60.0,60.0,0.105,0.012,0.235
```

## Wyniki

### Osiągi systemu
- Dokładność pozycjonowania: 1-3 mm (MAE)
- Powtarzalność: <2 mm (std)
- Histereza: <3 mm
- Czas predykcji: <5 ms
- Czas pomiaru: 2-5 s (z Kalmanem)

### Przykładowe metryki treningu
```
Epoch 800/800
Train Loss: 0.0001234
Val Loss: 0.0001456
R² Score: 0.9987
MAE: 1.2 mm
```

## Troubleshooting

### Problem: Brak połączenia z robotem
Sprawdź:
- Czy robot jest podłączony do sieci WiFi
- Czy IP w konfiguracji jest poprawne
- Czy serwer WebSocket działa na ESP32

### Problem: Niska dokładność
Sprawdź:
- Czy kalibracja kamery jest aktualna
- Czy oświetlenie jest stabilne
- Czy markery są dobrze widoczne
- Czy zebrano wystarczająco danych treningowych

### Problem: Filtr Kalmana niestabilny
Dostosuj parametry:
```python
# Zwiększ responsywność
vision.set_kalman_parameters(
    process_noise=1.0e-2,  # Wyższy
    measurement_noise=1.0e-2
)

# Zwiększ stabilność
vision.set_kalman_parameters(
    process_noise=1.0e-4,  # Niższy
    measurement_noise=1.0e-2
)
```

## Autorzy

Projekt dyplomowy - System sterowania robotem continuum

Projekt bazuje na pracy: [Continuum Robot by VisakanMathy](https://github.com/VisakanMathy/Continuum-Robot)

## Licencja

MIT License

## Cytowanie

Jeśli używasz tego kodu w swoich badaniach, proszę cytować:
```bibtex
@misc{continuum_robot_2025,
  title={Neural Network-Based Control System for Continuum Robot},
  author={xGranolah},
  year={2025},
  publisher={GitHub},
  url={https://github.com/xGranolah/ContinuumRobot}
}
```

## Kontakt

W razie pytań lub problemów, otwórz issue na GitHubie.
