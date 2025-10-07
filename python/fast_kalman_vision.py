
import numpy as np
import cv2
import cv2.aruco as aruco
import time
from dataclasses import dataclass
from typing import Optional, Tuple, List
import threading
from collections import deque



class FastKalmanFilter3D:
    
    def __init__(self, 
                 dt: float = 0.01,  # 
                 process_noise: float = 0.5,  
                 measurement_noise: float = 1.5,  
                 initial_position: Optional[np.ndarray] = None):
        """
        Args:
            dt: Okres próbkowania w sekundach (0.01 = 100Hz)
            process_noise: Szum procesu (większy = szybsza reakcja)
            measurement_noise: Szum pomiaru (mniejszy = większe zaufanie)
        """
        self.dt = dt
        self.initialized = False
        
        # Stan: [x, y, z, vx, vy, vz]
        self.state = np.zeros(6)
        if initial_position is not None:
            self.state[:3] = initial_position
            self.initialized = True
        
        # Macierz przejścia stanu (model ruchu)
        self.F = np.array([
            [1, 0, 0, dt, 0,  0],   
            [0, 1, 0, 0,  dt, 0],   
            [0, 0, 1, 0,  0,  dt],  
            [0, 0, 0, 1,  0,  0],   
            [0, 0, 0, 0,  1,  0],   
            [0, 0, 0, 0,  0,  1]    
        ])
        
        # Macierz obserwacji
        self.H = np.array([
            [1, 0, 0, 0, 0, 0],
            [0, 1, 0, 0, 0, 0],
            [0, 0, 1, 0, 0, 0]
        ])
        
        # Macierz kowariancji szumu procesu 
        q = process_noise
        self.Q = np.array([
            [dt**4/4, 0, 0, dt**3/2, 0, 0],
            [0, dt**4/4, 0, 0, dt**3/2, 0],
            [0, 0, dt**4/4, 0, 0, dt**3/2],
            [dt**3/2, 0, 0, dt**2, 0, 0],
            [0, dt**3/2, 0, 0, dt**2, 0],
            [0, 0, dt**3/2, 0, 0, dt**2]
        ]) * q**2
        
        # Macierz kowariancji szumu pomiaru 
        self.R = np.eye(3) * measurement_noise**2
        
        # Macierz kowariancji błędu estymacji 
        self.P = np.eye(6) * 10  
        
        # Historia dla analizy 
        self.innovation_history = deque(maxlen=50)  
        
    def predict(self) -> np.ndarray:
        """Szybka predykcja"""
        self.state = self.F @ self.state
        self.P = self.F @ self.P @ self.F.T + self.Q
        return self.state[:3].copy()
    
    def update(self, measurement: np.ndarray) -> np.ndarray:
        """Szybka aktualizacja"""
        if not self.initialized:
            self.state[:3] = measurement
            self.state[3:6] = 0  
            self.initialized = True
            return measurement.copy()
        
        y = measurement - self.H @ self.state
        
        S = self.H @ self.P @ self.H.T + self.R
        
        try:
            K = self.P @ self.H.T @ np.linalg.inv(S)
        except np.linalg.LinAlgError:
            K = self.P @ self.H.T @ np.linalg.pinv(S)
        
        self.state = self.state + K @ y
        
        I_KH = np.eye(6) - K @ self.H
        self.P = I_KH @ self.P @ I_KH.T + K @ self.R @ K.T
        
        self.innovation_history.append(np.linalg.norm(y))
        
        return self.state[:3].copy()
    
    def get_velocity(self) -> np.ndarray:
        """Zwróć estymowaną prędkość [vx, vy, vz] w mm/s"""
        return self.state[3:6].copy()
    
    def get_uncertainty(self) -> float:
        """Zwróć średnią niepewność pozycji w mm"""
        return np.sqrt(np.mean(np.diag(self.P[:3, :3])))
    
    def reset(self, position: Optional[np.ndarray] = None):
        self.state = np.zeros(6)
        if position is not None:
            self.state[:3] = position
            self.initialized = True
        else:
            self.initialized = False
        self.P = np.eye(6) * 10  
        self.innovation_history.clear()



@dataclass
class FastMeasurementResult:
    """Wynik pomiaru z informacjami o wydajności"""
    position_mm: np.ndarray
    raw_position_mm: np.ndarray
    filtered: bool
    uncertainty_mm: float
    num_samples: int
    timestamp: float
    detected: bool
    fps: float 
    processing_time: float  


class FastVisionMeasurement:
    
    def __init__(self, use_kalman: bool = True):
        self.CAMERA_SOURCE = 0
        self.DESIRED_WIDTH = 1280  
        self.DESIRED_HEIGHT = 720  
        
        self.CHARUCO_SQUARES_X = 5
        self.CHARUCO_SQUARES_Y = 7
        self.CHARUCO_SQUARE_LENGTH = 0.035
        self.CHARUCO_MARKER_LENGTH = 0.0175
        self.ARUCO_DICT_TYPE = aruco.DICT_6X6_250
        
        self.END_EFFECTOR_MARKER_ID = 50
        self.MARKER_SIZE_METERS = 0.020
        
        try:
            self.camera_matrix = np.load('droidcam_camera_matrixchA_1920x1080.npy')
            self.dist_coeffs = np.load('droidcam_dist_coeffschA_1920x1080.npy')
            
            scale_x = self.DESIRED_WIDTH / 1920
            scale_y = self.DESIRED_HEIGHT / 1080
            
            self.camera_matrix = self.camera_matrix.copy()
            self.camera_matrix[0, 0] *= scale_x  # fx
            self.camera_matrix[1, 1] *= scale_y  # fy  
            self.camera_matrix[0, 2] *= scale_x  # cx
            self.camera_matrix[1, 2] *= scale_y  # cy
            
            print("Kalibracja kamery wczytana i przeskalowana")
        except Exception as e:
            print(f"Błąd wczytywania kalibracji kamery: {e}")
            self.camera_matrix = None
            self.dist_coeffs = None
        
        self.aruco_dict = aruco.getPredefinedDictionary(self.ARUCO_DICT_TYPE)
        

        detector_params = aruco.DetectorParameters()
        detector_params.minMarkerPerimeterRate = 0.03 
        detector_params.maxMarkerPerimeterRate = 4.0   
        detector_params.adaptiveThreshWinSizeMin = 3  
        detector_params.adaptiveThreshWinSizeMax = 23
        detector_params.adaptiveThreshWinSizeStep = 10 
        detector_params.cornerRefinementMethod = aruco.CORNER_REFINE_SUBPIX
        detector_params.cornerRefinementWinSize = 3    
        detector_params.cornerRefinementMaxIterations = 15  
        
        self.detector = aruco.ArucoDetector(self.aruco_dict, detector_params)
        self.charuco_board = aruco.CharucoBoard(
            (self.CHARUCO_SQUARES_X, self.CHARUCO_SQUARES_Y),
            self.CHARUCO_SQUARE_LENGTH,
            self.CHARUCO_MARKER_LENGTH,
            self.aruco_dict
        )
        
        self.use_kalman = use_kalman
        self.kalman = FastKalmanFilter3D(
            dt=0.01,  
            process_noise=0.8,  
            measurement_noise=1.0  
        ) if use_kalman else None
        

        self.frame_times = deque(maxlen=30)
        self.processing_times = deque(maxlen=30)
        
        self.cap = None
    
    def vecs_to_transform_matrix(self, rvec, tvec):
        """Konwersja wektorów rotacji i translacji"""
        T = np.eye(4, dtype=np.float32)  
        R, _ = cv2.Rodrigues(rvec)
        T[:3, :3] = R
        T[:3, 3] = tvec.flatten()
        return T
    
    def measure_single_frame_fast(self, frame: np.ndarray) -> Optional[np.ndarray]:
        start_time = time.time()
        

        if len(frame.shape) == 3:
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        else:
            gray = frame
        
        corners, ids, _ = self.detector.detectMarkers(gray)
        
        if ids is None:
            return None
        

        ret_charuco, charuco_corners, charuco_ids = aruco.interpolateCornersCharuco(
            corners, ids, gray, self.charuco_board
        )
        
        if not ret_charuco or len(charuco_corners) <= 4:
            return None
        
        retval, rvec_board, tvec_board = aruco.estimatePoseCharucoBoard(
            charuco_corners, charuco_ids, self.charuco_board,
            self.camera_matrix, self.dist_coeffs, None, None
        )
        
        if not retval:
            return None
        
        effector_mask = ids.flatten() == self.END_EFFECTOR_MARKER_ID
        effector_indices = np.where(effector_mask)[0]
        
        if len(effector_indices) == 0:
            return None
        
        idx = effector_indices[0]
        rvec_eff, tvec_eff, _ = aruco.estimatePoseSingleMarkers(
            corners[idx], self.MARKER_SIZE_METERS,
            self.camera_matrix, self.dist_coeffs
        )
        
        if rvec_eff is None:
            return None
        

        T_cam_to_board = self.vecs_to_transform_matrix(rvec_board, tvec_board)
        T_cam_to_effector = self.vecs_to_transform_matrix(rvec_eff[0], tvec_eff[0])
        
        T_board_to_effector = np.linalg.solve(T_cam_to_board, T_cam_to_effector)
        
        position = T_board_to_effector[:3, 3] * 1000.0  
        
        processing_time = time.time() - start_time
        self.processing_times.append(processing_time)
        
        return position
    
    def measure_with_fast_kalman(self, 
                                measurement_time: float = 2.0,  
                                show_preview: bool = True,
                                target_fps: int = 60) -> Optional[FastMeasurementResult]:
        """
        Pomiar z filtrem Kalmana
        
        Args:
            measurement_time: Czas pomiaru (skrócony domyślnie do 2s)
            show_preview: Czy pokazywać podgląd
            target_fps: Docelowe FPS (60 Hz)
        """
        if self.camera_matrix is None:
            print("Brak kalibracji kamery!")
            return None
        

        self.cap = cv2.VideoCapture(self.CAMERA_SOURCE, cv2.CAP_DSHOW)  
        if not self.cap.isOpened():
            self.cap = cv2.VideoCapture(self.CAMERA_SOURCE)  
        
        if not self.cap.isOpened():
            print("Nie można otworzyć kamery!")
            return None
        
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.DESIRED_WIDTH)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.DESIRED_HEIGHT)
        self.cap.set(cv2.CAP_PROP_FPS, target_fps) 
        self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)    
        
        print(f"SZYBKI pomiar z filtrem Kalmana przez {measurement_time}s...")
        print(f"   Docelowe FPS: {target_fps} Hz")
        print(f"   Rozdzielczość: {self.DESIRED_WIDTH}x{self.DESIRED_HEIGHT}")
        
        raw_measurements = []
        filtered_positions = []
        start_time = time.time()
        last_prediction_time = start_time
        frame_count = 0
        
        min_frame_time = 1.0 / target_fps
        
        while time.time() - start_time < measurement_time:
            frame_start = time.time()
            current_time = time.time()
            dt = current_time - last_prediction_time
            
            ret, frame = self.cap.read()
            if not ret:
                continue
            
            frame_count += 1
            
            if self.kalman and self.kalman.initialized and dt > 0.008: 
                predicted_pos = self.kalman.predict()
                last_prediction_time = current_time
            
            measured_pos = self.measure_single_frame_fast(frame)
            
            if measured_pos is not None:
                raw_measurements.append(measured_pos)
                
                if self.kalman:
                    filtered_pos = self.kalman.update(measured_pos)
                    filtered_positions.append(filtered_pos)
                    
                    if show_preview:
                        self._draw_fast_visualization(
                            frame, measured_pos, filtered_pos, 
                            self.kalman.get_uncertainty(),
                            self.kalman.get_velocity(),
                            frame_count / (current_time - start_time)
                        )
                else:
                    filtered_positions.append(measured_pos)
                    
                    if show_preview:
                        cv2.putText(frame, f'Pos: [{measured_pos[0]:.1f}, {measured_pos[1]:.1f}, {measured_pos[2]:.1f}]mm',
                                  (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            else:
                if self.kalman and self.kalman.initialized:
                    predicted_pos = self.kalman.state[:3]
                    filtered_positions.append(predicted_pos)
                    
                    if show_preview:
                        cv2.putText(frame, 'PREDICTION MODE',
                                  (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 165, 0), 2)
                        cv2.putText(frame, f'Predicted: [{predicted_pos[0]:.1f}, {predicted_pos[1]:.1f}, {predicted_pos[2]:.1f}]mm',
                                  (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 165, 0), 2)
            
            if show_preview:
                remaining = measurement_time - (current_time - start_time)
                current_fps = frame_count / (current_time - start_time) if current_time > start_time else 0
                
                cv2.putText(frame, f'Time: {remaining:.1f}s | FPS: {current_fps:.1f}', 
                          (10, frame.shape[0] - 20), 
                          cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
                
                cv2.imshow('FAST Kalman Measurement', frame)
                if cv2.waitKey(1) & 0xFF == ord('q'):
                    break
            
            frame_time = time.time() - frame_start
            self.frame_times.append(frame_time)
            
            sleep_time = max(0, min_frame_time - frame_time)
            if sleep_time > 0:
                time.sleep(sleep_time)
        
        self.cap.release()
        if show_preview:
            cv2.destroyAllWindows()
        
        if len(filtered_positions) == 0:
            print("Brak pomiarów!")
            return None
        
        total_time = time.time() - start_time
        actual_fps = frame_count / total_time
        avg_processing_time = np.mean(self.processing_times) if self.processing_times else 0
        
        if self.kalman:
            final_position = filtered_positions[-1]
            final_uncertainty = self.kalman.get_uncertainty()
        else:
            final_position = np.mean(filtered_positions, axis=0)
            final_uncertainty = np.std(filtered_positions) if len(filtered_positions) > 1 else 0
        
        raw_position = np.mean(raw_measurements, axis=0) if raw_measurements else final_position
        
        result = FastMeasurementResult(
            position_mm=final_position,
            raw_position_mm=raw_position,
            filtered=self.use_kalman,
            uncertainty_mm=final_uncertainty,
            num_samples=len(raw_measurements),
            timestamp=time.time(),
            detected=len(raw_measurements) > 0,
            fps=actual_fps,
            processing_time=avg_processing_time
        )
        
        # Wyświetl podsumowanie
        print(f"\nWYNIKI SZYBKIEGO POMIARU:")
        print(f"Pozycja: [{final_position[0]:.1f}, {final_position[1]:.1f}, {final_position[2]:.1f}] mm")
        print(f"Wydajność:")
        print(f"   - Rzeczywiste FPS: {actual_fps:.1f} Hz")
        print(f"   - Czas przetwarzania: {avg_processing_time*1000:.1f} ms/ramka")
        print(f"   - Wykrycia: {len(raw_measurements)}/{frame_count} ramek ({100*len(raw_measurements)/frame_count:.1f}%)")
        
        if self.kalman:
            print(f"Filtr Kalmana:")
            print(f"   - Niepewność: {final_uncertainty:.2f} mm")
            if len(raw_measurements) > 1:
                diff = np.linalg.norm(final_position - raw_position)
                print(f"   - Różnica surowy vs filtrowany: {diff:.2f} mm")
        
        return result
    
    def _draw_fast_visualization(self, frame, measured, filtered, uncertainty, velocity, fps):
        COLOR_MEASURED = (0, 255, 0)
        COLOR_FILTERED = (255, 0, 255)
        COLOR_FPS = (255, 255, 0)
        
        y_offset = 30
        
        cv2.putText(frame, f'Kalman: [{filtered[0]:.1f}, {filtered[1]:.1f}, {filtered[2]:.1f}] mm',
                   (10, y_offset), cv2.FONT_HERSHEY_SIMPLEX, 0.7, COLOR_FILTERED, 2)
        y_offset += 30
        
        cv2.putText(frame, f'Raw: [{measured[0]:.1f}, {measured[1]:.1f}, {measured[2]:.1f}] mm',
                   (10, y_offset), cv2.FONT_HERSHEY_SIMPLEX, 0.5, COLOR_MEASURED, 1)
        y_offset += 25
        
        speed = np.linalg.norm(velocity)
        cv2.putText(frame, f'Unc: {uncertainty:.1f}mm | Speed: {speed:.0f}mm/s | FPS: {fps:.0f}',
                   (10, y_offset), cv2.FONT_HERSHEY_SIMPLEX, 0.5, COLOR_FPS, 1)




def demo_speed_comparison():
    """Porównanie prędkości standardowego vs szybkiego filtru"""
    
    print("\n" + "="*60)
    print(" PORÓWNANIE PRĘDKOŚCI FILTRÓW")
    print("="*60)
    
    print("\nTEST STANDARDOWEGO FILTRU:")
    try:
        from kalman_filter_vision import EnhancedVisionMeasurement
        standard_vision = EnhancedVisionMeasurement(use_kalman=True)
        
        start_time = time.time()
        result_std = standard_vision.measure_with_kalman(
            measurement_time=2.0, 
            show_preview=False
        )
        std_time = time.time() - start_time
        
        if result_std:
            print(f"Czas: {std_time:.2f}s, Próbek: {result_std.num_samples}")
        else:
            print("Brak wyników")
            
    except ImportError:
        print("Standardowy filtr niedostępny")
        std_time = float('inf')
    
    print("\nTEST SZYBKIEGO FILTRU:")
    fast_vision = FastVisionMeasurement(use_kalman=True)
    
    start_time = time.time()
    result_fast = fast_vision.measure_with_fast_kalman(
        measurement_time=2.0, 
        show_preview=False,
        target_fps=60
    )
    fast_time = time.time() - start_time
    
    if result_fast:
        print(f"Czas: {fast_time:.2f}s, Próbek: {result_fast.num_samples}")
        print(f"   FPS: {result_fast.fps:.1f} Hz")
        print(f"   Przetwarzanie: {result_fast.processing_time*1000:.1f} ms/ramka")
    else:
        print("Brak wyników")
        return
    
    if std_time != float('inf'):
        speedup = std_time / fast_time
        print(f"\nWYNIKI PORÓWNANIA:")
        print(f"   Przyspieszenie: {speedup:.1f}x")
        print(f"   Różnica czasu: {std_time - fast_time:.2f}s")


def demo_fast_kalman():
    """Demonstracja szybkiego filtru Kalmana"""
    
    print("\n" + "="*60)
    print(" DEMONSTRACJA SZYBKIEGO FILTRU KALMANA")
    print("="*60)
    
    vision = FastVisionMeasurement(use_kalman=True)
    
    print("\nTEST SZYBKIEGO FILTRU (60 FPS):")
    result = vision.measure_with_fast_kalman(
        measurement_time=3.0, 
        show_preview=True,
        target_fps=60
    )
    
    if result:
        print(f"\nWYNIKI:")
        print(f"   Pozycja: {result.position_mm}")
        print(f"   FPS: {result.fps:.1f} Hz")
        print(f"   Niepewność: {result.uncertainty_mm:.2f} mm")
        
        # Test różnych częstotliwości
        print("\nTEST RÓŻNYCH CZĘSTOTLIWOŚCI:")
        for target_fps in [30, 60, 100]:
            print(f"\nTest {target_fps} FPS:")
            test_result = vision.measure_with_fast_kalman(
                measurement_time=2.0,
                show_preview=False,
                target_fps=target_fps
            )
            if test_result:
                print(f"   Rzeczywiste FPS: {test_result.fps:.1f}")
                print(f"   Czas przetwarzania: {test_result.processing_time*1000:.1f} ms")
    
    print("\nDemonstracja zakończona!")


if __name__ == "__main__":
    print("SZYBKI FILTR KALMANA - TESTY")
    print("1. demo_fast_kalman() - demonstracja szybkiego filtru")  
    print("2. demo_speed_comparison() - porównanie z standardowym")
    
    choice = input("\nWybierz test (1/2): ").strip()
    
    if choice == "1":
        demo_fast_kalman()
    elif choice == "2":
        demo_speed_comparison()
    else:
        print("Domyślnie uruchamiam demonstrację...")
        demo_fast_kalman()