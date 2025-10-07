from queue import Queue, Empty
import torch
import torch.nn as nn
import numpy as np
import joblib
import os
import json
import time
import threading
import websockets.sync.client
import websockets.exceptions
import pickle
import cv2
import cv2.aruco as aruco
import pandas as pd
import matplotlib.pyplot as plt
from datetime import datetime
from dataclasses import dataclass
from typing import Optional, Tuple, List


try:
    from robot_testing import RobotTestSuite
    from visualization_system import ScientificVisualizationSystem
    print(" Moduły testowania i wizualizacji załadowane")
except ImportError:
    print(" Moduły testowania i wizualizacji nie są dostępne")
    RobotTestSuite = None
    ScientificVisualizationSystem = None

try:
    from kalman_filter_vision import KalmanFilter3D, EnhancedVisionMeasurement, MeasurementResult
    print(" Moduł filtra Kalmana załadowany")
    KALMAN_AVAILABLE = True
except ImportError:
    print(" Moduł filtra Kalmana nie jest dostępny")
    KALMAN_AVAILABLE = False
    KalmanFilter3D = None
    EnhancedVisionMeasurement = None
    MeasurementResult = None


class SegmentIKNet(nn.Module):
    def __init__(self, input_size, output_size, hidden_dims, dropout_rate=0.0):
        super(SegmentIKNet, self).__init__()
        layers = []
        prev_size = input_size
        for hidden_size in hidden_dims:
            layers.extend([
                nn.Linear(prev_size, hidden_size),
                nn.BatchNorm1d(hidden_size),
                nn.ReLU(),
                nn.Dropout(dropout_rate)
            ])
            prev_size = hidden_size
        layers.append(nn.Linear(prev_size, output_size))
        self.network = nn.Sequential(*layers)
    
    def forward(self, x):
        return self.network(x)

class DualSegmentPredictor:
    def __init__(self, model_dir):
        self.model_dir = model_dir
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        with open(os.path.join(model_dir, 'config.json'), 'r') as f:
            self.config = json.load(f)
        self.scaler_x_A = joblib.load(os.path.join(model_dir, 'x_scaler_segment1.joblib'))
        self.scaler_y_A = joblib.load(os.path.join(model_dir, 'y_scaler_segment1.joblib'))
        self.scaler_x_B = joblib.load(os.path.join(model_dir, 'x_scaler_segment2.joblib'))
        self.scaler_y_B = joblib.load(os.path.join(model_dir, 'y_scaler_segment2.joblib'))
        input_size = 7 if self.config.get('use_orientation', False) else 3
        self.model_segment1 = SegmentIKNet(
            input_size=input_size, output_size=3,
            hidden_dims=self.config['hidden_dims']['segment1'], dropout_rate=0
        ).to(self.device)
        self.model_segment2 = SegmentIKNet(
            input_size=input_size + 3, output_size=3,
            hidden_dims=self.config['hidden_dims']['segment2'], dropout_rate=0
        ).to(self.device)
        checkpoint_seg1 = torch.load(os.path.join(model_dir, 'best_model_segment1.pth'), map_location=self.device)
        checkpoint_seg2 = torch.load(os.path.join(model_dir, 'best_model_segment2.pth'), map_location=self.device)
        self.model_segment1.load_state_dict(checkpoint_seg1['model_state_dict'])
        self.model_segment2.load_state_dict(checkpoint_seg2['model_state_dict'])
        self.model_segment1.eval()
        self.model_segment2.eval()
        print(f" DualSegmentPredictor załadowany z: {os.path.basename(model_dir)}")
        print(f"   Segment 1 R²: {checkpoint_seg1['metrics']['r2']:.4f}")
        print(f"   Segment 2 R²: {checkpoint_seg2['metrics']['r2']:.4f}")

    def predict(self, position_mm, orientation_quat=None):
        position_m = np.array(position_mm) / 1000.0
        input_features = position_m
        
        if self.config.get('use_orientation', False):
            if orientation_quat is None:
                orientation_quat = [0.0, 0.0, 0.0, 1.0]
            input_features = np.concatenate([position_m, orientation_quat])

        input_norm = self.scaler_x_A.transform([input_features])
        input_tensor = torch.FloatTensor(input_norm).to(self.device)
        with torch.no_grad():
            seg1_norm = self.model_segment1(input_tensor)
            combined_input = torch.cat([input_tensor, seg1_norm], dim=1)
            seg2_norm = self.model_segment2(combined_input)
            seg1_raw = self.scaler_y_A.inverse_transform(seg1_norm.cpu().numpy())[0]
            seg2_raw = self.scaler_y_B.inverse_transform(seg2_norm.cpu().numpy())[0]
        full_commands = np.zeros(6)
        full_commands[[0, 2, 4]] = seg1_raw
        full_commands[[1, 3, 5]] = seg2_raw
        return np.clip(
            full_commands,
            self.config['motor_limits'][0],
            self.config['motor_limits'][1]
        )


class VisionMeasurement:
    """Klasa do pomiaru pozycji końcówki za pomocą kamery i tablicy ChArUco"""
    
    def __init__(self, use_kalman=False):
        self.CAMERA_SOURCE = 0
        self.DESIRED_WIDTH = 1920
        self.DESIRED_HEIGHT = 1080
        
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
            print(" Kalibracja kamery wczytana")
        except Exception as e:
            print(f" Błąd wczytywania kalibracji kamery: {e}")
            self.camera_matrix = None
            self.dist_coeffs = None
        
        self.aruco_dict = aruco.getPredefinedDictionary(self.ARUCO_DICT_TYPE)
        self.detector = aruco.ArucoDetector(self.aruco_dict, aruco.DetectorParameters())
        self.charuco_board = aruco.CharucoBoard(
            (self.CHARUCO_SQUARES_X, self.CHARUCO_SQUARES_Y),
            self.CHARUCO_SQUARE_LENGTH,
            self.CHARUCO_MARKER_LENGTH,
            self.aruco_dict
        )
        
        self.use_kalman = use_kalman and KALMAN_AVAILABLE
        if self.use_kalman:
            self.enhanced_vision = EnhancedVisionMeasurement(use_kalman=True)
        else:
            self.enhanced_vision = None
        
        self.cap = None
    
    def vecs_to_transform_matrix(self, rvec, tvec):
        T = np.identity(4)
        R, _ = cv2.Rodrigues(rvec)
        T[:3, :3] = R
        T[:3, 3] = tvec.flatten()
        return T
    
    def measure_single_frame(self, frame: np.ndarray) -> Optional[np.ndarray]:
        """Zmierz pozycję z pojedynczej klatki"""
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        corners, ids, _ = self.detector.detectMarkers(frame)
        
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
        
        T_cam_to_board = self.vecs_to_transform_matrix(rvec_board, tvec_board)
        
        effector_indices = np.where(ids.flatten() == self.END_EFFECTOR_MARKER_ID)[0]
        if len(effector_indices) == 0:
            return None
        
        idx = effector_indices[0]
        rvec_eff, tvec_eff, _ = aruco.estimatePoseSingleMarkers(
            corners[idx], self.MARKER_SIZE_METERS,
            self.camera_matrix, self.dist_coeffs
        )
        
        if rvec_eff is None:
            return None
        
        T_cam_to_effector = self.vecs_to_transform_matrix(rvec_eff[0], tvec_eff[0])
        T_board_to_effector = np.linalg.inv(T_cam_to_board) @ T_cam_to_effector
        
        position = T_board_to_effector[:3, 3] * 1000.0  # Konwersja na mm
        return position
    
    def measure_current_position(self, measurement_time=3.0, show_preview=True, use_kalman_override=None):
        """
        Zmierz aktualną pozycję końcówki
        
        Args:
            measurement_time: Czas pomiaru w sekundach
            show_preview: Czy pokazywać podgląd
            use_kalman_override: Wymusza użycie lub nieużycie Kalmana (None = domyślne)
        """
        should_use_kalman = self.use_kalman
        if use_kalman_override is not None:
            should_use_kalman = use_kalman_override and KALMAN_AVAILABLE

        if should_use_kalman and self.enhanced_vision:
            result = self.enhanced_vision.measure_with_kalman(
                measurement_time=measurement_time,
                show_preview=show_preview,
                show_kalman_info=True
            )
            if result:
                return result.position_mm
            else:
                return None
        
        if self.camera_matrix is None:
            print(" Brak kalibracji kamery!")
            return None
        

        self.cap = cv2.VideoCapture(self.CAMERA_SOURCE, cv2.CAP_MSMF)
        if not self.cap.isOpened():
            print(" Nie można otworzyć kamery!")
            return None
        
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.DESIRED_WIDTH)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.DESIRED_HEIGHT)
        
        print(f" Rozpoczynam pomiar przez {measurement_time}s...")
        if show_preview:
            print("   Pokazuję podgląd kamery - naciśnij 'q' aby zakończyć wcześniej")
        
        measurements = []
        start_time = time.time()
        
        while time.time() - start_time < measurement_time:
            ret, frame = self.cap.read()
            if not ret:
                continue
            
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            corners, ids, _ = self.detector.detectMarkers(frame)
            
            if ids is not None and show_preview:
                aruco.drawDetectedMarkers(frame, corners, ids)
            
            position_measured = False
            
            if ids is not None:
                ret_charuco, charuco_corners, charuco_ids = aruco.interpolateCornersCharuco(
                    corners, ids, gray, self.charuco_board
                )
                
                if ret_charuco and len(charuco_corners) > 4:
                    retval, rvec_board, tvec_board = aruco.estimatePoseCharucoBoard(
                        charuco_corners, charuco_ids, self.charuco_board,
                        self.camera_matrix, self.dist_coeffs, None, None
                    )
                    
                    if retval:
                        T_cam_to_board = self.vecs_to_transform_matrix(rvec_board, tvec_board)
                        
                        if show_preview:
                            cv2.drawFrameAxes(frame, self.camera_matrix, self.dist_coeffs,
                                            rvec_board, tvec_board, 0.05)
                        
                        effector_indices = np.where(ids.flatten() == self.END_EFFECTOR_MARKER_ID)[0]
                        if len(effector_indices) > 0:
                            idx = effector_indices[0]
                            rvec_eff, tvec_eff, _ = aruco.estimatePoseSingleMarkers(
                                corners[idx], self.MARKER_SIZE_METERS,
                                self.camera_matrix, self.dist_coeffs
                            )
                            
                            if rvec_eff is not None:
                                T_cam_to_effector = self.vecs_to_transform_matrix(rvec_eff[0], tvec_eff[0])
                                T_board_to_effector = np.linalg.inv(T_cam_to_board) @ T_cam_to_effector
                                
                                position = T_board_to_effector[:3, 3]
                                measurements.append(position)
                                position_measured = True
                                
                                if show_preview:
                                    cv2.drawFrameAxes(frame, self.camera_matrix, self.dist_coeffs,
                                                    rvec_eff[0], tvec_eff[0], 0.02)
                                    
                                    pos_mm = position * 1000
                                    cv2.putText(frame, f'Pos: [{pos_mm[0]:.1f}, {pos_mm[1]:.1f}, {pos_mm[2]:.1f}]mm',
                                              (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
                                    cv2.putText(frame, f'Samples: {len(measurements)}',
                                              (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            
            if show_preview:
                if not position_measured:
                    cv2.putText(frame, 'NO DETECTION - Check markers!',
                              (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
                
                remaining_time = measurement_time - (time.time() - start_time)
                cv2.putText(frame, f'Time: {remaining_time:.1f}s',
                          (10, frame.shape[0] - 20), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
                
                cv2.imshow('Position Measurement', frame)
                
                if cv2.waitKey(1) & 0xFF == ord('q'):
                    break
            
            time.sleep(0.05)
        
        self.cap.release()
        if show_preview:
            cv2.destroyAllWindows()
        
        if len(measurements) < 5:
            print(f" Zbyt mało pomiarów ({len(measurements)})! Sprawdź widoczność markerów.")
            return None
        
        avg_position = np.mean(measurements, axis=0)
        position_std = np.std(measurements, axis=0)
        max_std = np.max(position_std)
        
        print(f" Zmierzono pozycję: [{avg_position[0]*1000:.1f}, {avg_position[1]*1000:.1f}, {avg_position[2]*1000:.1f}] mm")
        print(f"   Jakość: {len(measurements)} próbek, odchylenie {max_std*1000:.1f}mm")
        
        if max_std > 0.005:
            print("    Duże odchylenie - sprawdź stabilność setupu")
        
        return avg_position * 1000.0 
    
    def reset_kalman(self, initial_position: Optional[np.ndarray] = None):
        """Resetuj filtr Kalmana"""
        if self.enhanced_vision:
            self.enhanced_vision.reset_kalman(initial_position)
    
    def set_kalman_parameters(self, process_noise: float = None, measurement_noise: float = None):
            """Dostosuj parametry filtru Kalmana"""
            if self.enhanced_vision and self.enhanced_vision.kalman:
                self.enhanced_vision.kalman.set_parameters(process_noise, measurement_noise)

class LiveVisionPreview:
    """Klasa do podglądu pozycji na żywo podczas sterowania"""
    
    def __init__(self, adapter=None, use_kalman=False):
        self.vision = VisionMeasurement(use_kalman=use_kalman)
        self.adapter = adapter
        self.is_running = False
        self.preview_thread = None
        self.target_position = None
        self.target_coordinate_system = None
        self.show_target = False
        self.use_kalman = use_kalman and KALMAN_AVAILABLE
        

        if self.use_kalman:
            self.kalman = KalmanFilter3D(
                dt=0.1,                 # z master_collector
                process_noise=1.0e-2,   # zwiększone dla lepszego wygładzenia
                measurement_noise=5.0e-2  # zwiększone dla lepszego wygładzenia
            )
        else:
            self.kalman = None
    
    def set_target_position(self, target_pos_mm, coordinate_system='NEW'):
        """Ustaw pozycję docelową do wyświetlenia"""
        self.target_position = np.array(target_pos_mm)
        self.target_coordinate_system = coordinate_system
        self.show_target = True
    
    def clear_target(self):
        """Usuń pozycję docelową"""
        self.show_target = False
        self.target_position = None
        self.target_coordinate_system = None
    
    def update_kalman_parameters(self, process_noise=None, measurement_noise=None):
        """NOWA METODA: Aktualizuj parametry Kalmana na żywo"""
        if self.kalman:
            self.kalman.set_parameters(process_noise, measurement_noise)
            print(f"Aktualizowano parametry Kalmana w podglądzie na żywo")
        else:
            print("Filtr Kalmana nie jest aktywny")
    
    def toggle_kalman(self):
        """Przełącz filtr Kalmana"""
        if KALMAN_AVAILABLE:
            self.use_kalman = not self.use_kalman
            if self.use_kalman and self.kalman is None:
                self.kalman = KalmanFilter3D(
                    dt=0.1,
                    process_noise=1.0e-2,   
                    measurement_noise=5.0e-2 
                )
            elif not self.use_kalman and self.kalman:
                self.kalman.reset()
            print(f"Filtr Kalmana: {'WŁĄCZONY' if self.use_kalman else 'WYŁĄCZONY'}")
        else:
            print("Filtr Kalmana nie jest dostępny")
    
    def start_preview(self):
        """Uruchom podgląd na żywo w osobnym wątku"""
        if self.is_running:
            print("Podgląd już jest uruchomiony")
            return
        
        self.is_running = True
        self.preview_thread = threading.Thread(target=self._preview_worker, daemon=True)
        self.preview_thread.start()
    
    def stop_preview(self):
        """Zatrzymaj podgląd na żywo"""
        if self.is_running:
            self.is_running = False
            if self.preview_thread:
                self.preview_thread.join(timeout=1.0)
            print("Podgląd zatrzymany")
    
    def _preview_worker(self):
        """Wątek podglądu na żywo z obsługą aktualizacji parametrów na żywo"""
        if self.vision.camera_matrix is None:
            print("Brak kalibracji kamery dla podglądu!")
            return
        
        cap = cv2.VideoCapture(self.vision.CAMERA_SOURCE, cv2.CAP_MSMF)
        if not cap.isOpened():
            print("Nie można otworzyć kamery dla podglądu!")
            return
        
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.vision.DESIRED_WIDTH)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.vision.DESIRED_HEIGHT)
        
        print("Podgląd na żywo uruchomiony - naciśnij:")
        print("  'q' - zakończyć")
        if self.use_kalman:
            print("  'k' - przełączyć Kalman on/off")
            print("  's' - smooth mode (więcej wygładzenia)")
            print("  'r' - responsive mode (mniej wygładzenia)")
        
        last_time = time.time()
        last_valid_board_pose = None
        
        while self.is_running:
            ret, frame = cap.read()
            if not ret:
                continue
            
            current_time = time.time()
            dt = current_time - last_time
            last_time = current_time

            if self.use_kalman and self.kalman and dt > 0.001:
                self.kalman.update_dt(dt)
            
            if self.use_kalman and self.kalman and self.kalman.initialized:
                predicted_pos = self.kalman.predict()

            current_position_mm = self.vision.measure_single_frame(frame)
            
            if current_position_mm is not None and self.use_kalman and self.kalman:
                filtered_pos_mm = self.kalman.update(current_position_mm)
                display_position = filtered_pos_mm
            else:
                display_position = current_position_mm
                if current_position_mm is None and self.use_kalman and self.kalman and self.kalman.initialized:
                    display_position = self.kalman.state[:3]
            
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            corners, ids, _ = self.vision.detector.detectMarkers(frame)
            if ids is not None:
                aruco.drawDetectedMarkers(frame, corners, ids)
            
            current_board_pose = None
            if ids is not None:
                ret_charuco, charuco_corners, charuco_ids = aruco.interpolateCornersCharuco(
                    corners, ids, gray, self.vision.charuco_board
                )
                
                if ret_charuco and len(charuco_corners) > 4:
                    retval, rvec_board, tvec_board = aruco.estimatePoseCharucoBoard(
                        charuco_corners, charuco_ids, self.vision.charuco_board,
                        self.vision.camera_matrix, self.vision.dist_coeffs, None, None
                    )
                    
                    if retval:
                        current_board_pose = (rvec_board, tvec_board)
                        last_valid_board_pose = current_board_pose
                        
                        cv2.drawFrameAxes(frame, self.vision.camera_matrix, self.vision.dist_coeffs,
                                        rvec_board, tvec_board, 0.05)
            
            target_drawn = False
            if self.show_target and self.target_position is not None:
                board_pose_for_target = current_board_pose or last_valid_board_pose
                
                if board_pose_for_target is not None:
                    rvec_board, tvec_board = board_pose_for_target
                    
                    try:
                        target_3d_for_display = np.array(self.target_position) / 1000.0
                        
                        if (self.adapter and self.adapter.is_calibrated and 
                            self.target_coordinate_system == 'OLD'):
                            try:
                                target_3d_for_display = self.adapter.transform_old_to_new(target_3d_for_display)
                            except Exception as e:
                                print(f"Błąd transformacji: {e}")
                        
                        target_2d, _ = cv2.projectPoints(
                            target_3d_for_display.reshape(1, 1, 3),
                            rvec_board, tvec_board,
                            self.vision.camera_matrix, self.vision.dist_coeffs
                        )
                        
                        target_2d = target_2d.reshape(2).astype(int)
                        frame_h, frame_w = frame.shape[:2]
                        
                        if 0 <= target_2d[0] < frame_w and 0 <= target_2d[1] < frame_h:
                            # Target w kadrze
                            cv2.circle(frame, tuple(target_2d), 15, (0, 255, 255), 3)
                            cv2.line(frame, (target_2d[0]-20, target_2d[1]), 
                                    (target_2d[0]+20, target_2d[1]), (0, 255, 255), 2)
                            cv2.line(frame, (target_2d[0], target_2d[1]-20), 
                                    (target_2d[0], target_2d[1]+20), (0, 255, 255), 2)
                            cv2.putText(frame, 'TARGET', (target_2d[0]+25, target_2d[1]-10),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
                            target_drawn = True
                        else:
                            center_x, center_y = frame_w // 2, frame_h // 2
                            dx = target_2d[0] - center_x
                            dy = target_2d[1] - center_y
                            
                            length = np.sqrt(dx*dx + dy*dy)
                            if length > 0:
                                dx_norm = dx / length
                                dy_norm = dy / length
                                
                                edge_x = center_x + int(dx_norm * (min(frame_w, frame_h) // 2 - 30))
                                edge_y = center_y + int(dy_norm * (min(frame_w, frame_h) // 2 - 30))
                                
                                cv2.arrowedLine(frame, (center_x, center_y), (edge_x, edge_y), 
                                              (0, 255, 255), 3, tipLength=0.3)
                                cv2.putText(frame, 'TARGET', (edge_x+10, edge_y-10),
                                          cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
                            target_drawn = True
                            
                    except Exception as e:
                        print(f"Błąd rysowania targetu: {e}")
                
                if not target_drawn:
                    cv2.putText(frame, f'TARGET: {self.target_position[0]:.0f},{self.target_position[1]:.0f},{self.target_position[2]:.0f}mm',
                              (10, frame.shape[0] - 80), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
                    cv2.putText(frame, '(Waiting for ChArUco board detection)', 
                              (10, frame.shape[0] - 50), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (100, 200, 255), 1)
            
            y_offset = 30
            if display_position is not None:
                if self.use_kalman and self.kalman and current_position_mm is not None:
                    cv2.putText(frame, f'Raw: [{current_position_mm[0]:.1f}, {current_position_mm[1]:.1f}, {current_position_mm[2]:.1f}]mm', 
                              (10, y_offset), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 1)
                    y_offset += 25
                    cv2.putText(frame, f'Kalman: [{display_position[0]:.1f}, {display_position[1]:.1f}, {display_position[2]:.1f}]mm', 
                              (10, y_offset), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 0, 255), 2)
                    y_offset += 30
                    if self.kalman.initialized:
                        uncertainty = self.kalman.get_uncertainty()
                        velocity = self.kalman.get_velocity()
                        speed = np.linalg.norm(velocity)
                        cv2.putText(frame, f'Uncertainty: {uncertainty:.1f}mm, Speed: {speed:.1f}mm/s', 
                                  (10, y_offset), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)
                        y_offset += 25
                else:
                    cv2.putText(frame, f'Position: [{display_position[0]:.1f}, {display_position[1]:.1f}, {display_position[2]:.1f}]mm', 
                              (10, y_offset), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
                    y_offset += 30
                
                if self.adapter and self.adapter.is_calibrated:
                    try:
                        old_pos_m = self.adapter.transform_new_to_old(display_position / 1000.0)
                        old_pos_mm = old_pos_m * 1000.0
                        cv2.putText(frame, f'Old coord: [{old_pos_mm[0]:.1f}, {old_pos_mm[1]:.1f}, {old_pos_mm[2]:.1f}]mm', 
                                  (10, y_offset), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (100, 100, 100), 1)
                        y_offset += 25
                    except:
                        pass
                
                if self.show_target and self.target_position is not None:
                    coord_label = f"({self.target_coordinate_system})" if self.target_coordinate_system else ""
                    cv2.putText(frame, f'Target{coord_label}: [{self.target_position[0]:.1f}, {self.target_position[1]:.1f}, {self.target_position[2]:.1f}]mm', 
                              (10, y_offset), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
                    y_offset += 30
                    
                    try:
                        if self.adapter and self.adapter.is_calibrated:
                            try:
                                target_new_mm = self.adapter.transform_old_to_new(np.array(self.target_position) / 1000.0) * 1000.0 if self.target_coordinate_system == 'OLD' else np.array(self.target_position)
                                error = np.linalg.norm(display_position - target_new_mm)
                            except Exception:
                                error = np.linalg.norm(display_position - np.array(self.target_position))
                        else:
                            error = np.linalg.norm(display_position - np.array(self.target_position))
                        
                        color = (0, 255, 0) if error < 5 else (0, 165, 255) if error < 10 else (0, 0, 255)
                        cv2.putText(frame, f'Error: {error:.1f}mm', (10, y_offset), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
                        y_offset += 30
                    except Exception as e:
                        cv2.putText(frame, f'Error: calc failed', (10, y_offset), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
                        y_offset += 30
            else:
                status_text = 'NO DETECTION'
                if self.use_kalman and self.kalman and self.kalman.initialized:
                    status_text += ' - Using Kalman prediction'
                cv2.putText(frame, status_text, (10, y_offset), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
                y_offset += 30
            
            kalman_status = f"Kalman: {'ON' if self.use_kalman else 'OFF'}"
            if KALMAN_AVAILABLE:
                kalman_status += " (K=toggle, S=smooth, R=responsive)"
            cv2.putText(frame, kalman_status, (10, frame.shape[0] - 50), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 1)
            
            if self.show_target and self.target_position is not None:
                target_status = "TARGET: " + ("VISIBLE" if target_drawn else "WAITING FOR BOARD")
                cv2.putText(frame, target_status, (10, frame.shape[0] - 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 1)
            else:
                cv2.putText(frame, 'Live Preview - Press Q to close', (10, frame.shape[0] - 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
            
            cv2.imshow('Robot Live Preview', frame)
            key = cv2.waitKey(1) & 0xFF
            
            if key == ord('q'):
                self.is_running = False
                break
            elif key == ord('k') and KALMAN_AVAILABLE:
                self.toggle_kalman()
            elif key == ord('s') and KALMAN_AVAILABLE and self.kalman:  
                self.update_kalman_parameters(process_noise=5.0e-3, measurement_noise=1.0e-1)
                print("SMOOTH MODE: process=5e-3, measurement=1e-1")
            elif key == ord('r') and KALMAN_AVAILABLE and self.kalman:  
                self.update_kalman_parameters(process_noise=1.0e-2, measurement_noise=1.0e-2)
                print("RESPONSIVE MODE: process=1e-2, measurement=1e-2")
        
        cap.release()
        cv2.destroyAllWindows()
        print("Podgląd na żywo zakończony")


class SimpleTransformAdapter:
    """Prosty adapter do transformacji współrzędnych między starym a nowym układem."""
    
    def __init__(self):
        self.transform_matrix = None
        self.inverse_transform_matrix = None
        self.calibration_error = None
        self.is_calibrated = False
        self.calibration_points = []
    
    def quick_calibrate(self, old_positions, new_positions):
        """Szybka kalibracja z podanych punktów referencyjnych."""
        old_points = np.array(old_positions)
        new_points = np.array(new_positions)
        
        if len(old_points) < 1:
            raise ValueError("Potrzeba minimum 1 punktu do kalibracji")
        
        self.calibration_points = {
            'old_positions': old_positions,
            'new_positions': new_positions
        }
        
        if len(old_points) == 1:
            translation = new_points[0] - old_points[0]
            self.transform_matrix = np.eye(4)
            self.transform_matrix[:3, 3] = translation
            self.calibration_error = 0.0
            print(" Kalibracja z translacją (1 punkt)")
            
        else:
            old_centroid = np.mean(old_points, axis=0)
            new_centroid = np.mean(new_points, axis=0)
            
            old_centered = old_points - old_centroid
            new_centered = new_points - new_centroid
            
            H = old_centered.T @ new_centered
            U, S, Vt = np.linalg.svd(H)
            R = Vt.T @ U.T
            
            if np.linalg.det(R) < 0:
                Vt[-1, :] *= -1
                R = Vt.T @ U.T
            
            t = new_centroid - R @ old_centroid
            
            self.transform_matrix = np.eye(4)
            self.transform_matrix[:3, :3] = R
            self.transform_matrix[:3, 3] = t
            
            transformed_points = (R @ old_points.T).T + t
            errors = np.linalg.norm(transformed_points - new_points, axis=1)
            self.calibration_error = np.mean(errors)
            print(f" Kalibracja z rotacją i translacją ({len(old_points)} punktów)")
        
        self.inverse_transform_matrix = np.linalg.inv(self.transform_matrix)
        self.is_calibrated = True
        
        print(f" Kalibracja zakończona!")
        print(f"   Błąd transformacji: {self.calibration_error*1000:.2f}mm")
        
        return True
    
    def transform_old_to_new(self, old_position):
        """Transformuj pozycję ze starego układu do nowego."""
        if not self.is_calibrated:
            raise ValueError("Adapter nie jest skalibrowany!")
        
        old_pos = np.array(old_position)
        if old_pos.ndim == 1:
            old_pos = old_pos.reshape(1, -1)
        
        R = self.transform_matrix[:3, :3]
        t = self.transform_matrix[:3, 3]
        
        new_pos = (R @ old_pos.T).T + t
        
        return new_pos.squeeze() if new_pos.shape[0] == 1 else new_pos
    
    def transform_new_to_old(self, new_position):
        """Transformuj pozycję z nowego układu do starego."""
        if not self.is_calibrated:
            raise ValueError("Adapter nie jest skalibrowany!")
        
        new_pos = np.array(new_position)
        if new_pos.ndim == 1:
            new_pos = new_pos.reshape(1, -1)
        
        R_inv = self.inverse_transform_matrix[:3, :3]
        t_inv = self.inverse_transform_matrix[:3, 3]
        
        old_pos = (R_inv @ new_pos.T).T + t_inv
        
        return old_pos.squeeze() if old_pos.shape[0] == 1 else old_pos
    
    def save(self, filename):
        """Zapisz kalibrację do pliku"""
        if not self.is_calibrated:
            raise ValueError("Brak kalibracji do zapisania!")
        
        data = {
            'transform_matrix': self.transform_matrix,
            'inverse_transform_matrix': self.inverse_transform_matrix,
            'calibration_error': self.calibration_error,
            'calibration_points': self.calibration_points,
            'timestamp': time.strftime("%Y-%m-%d %H:%M:%S")
        }
        
        with open(filename, 'wb') as f:
            pickle.dump(data, f)
        
        print(f" Kalibracja zapisana: {filename}")
    
    def load(self, filename):
        """Wczytaj kalibrację z pliku"""
        try:
            with open(filename, 'rb') as f:
                data = pickle.load(f)
            
            self.transform_matrix = data['transform_matrix']
            self.inverse_transform_matrix = data['inverse_transform_matrix']
            self.calibration_error = data['calibration_error']
            self.calibration_points = data.get('calibration_points', [])
            self.is_calibrated = True
            
            print(f" Kalibracja wczytana: {filename}")
            print(f"   Błąd: {self.calibration_error*1000:.2f}mm")
            print(f"   Punktów kalibracyjnych: {len(self.calibration_points.get('old_positions', []))}")
            return True
            
        except Exception as e:
            print(f" Błąd wczytywania: {e}")
            self.is_calibrated = False
            return False


def robot_worker(robot_uri, command_queue, robot_params):
    print("[Robot Worker]  Wątek robota rozpoczyna pracę.")
    max_retries = 10
    retry_count = 0
    
    while retry_count < max_retries:
        try:
            with websockets.sync.client.connect(
                robot_uri, 
                ping_interval=None,  
                ping_timeout=None,   
                close_timeout=10,
                open_timeout=30
            ) as websocket:
                
                print(f"[Robot Worker]  Połączono z robotem: {robot_uri}")
                retry_count = 0
                time.sleep(3.0)
                
                payload_str = f"id=-1,current={robot_params['current']},microsteps={robot_params['microsteps']},accel={robot_params['accel']},speed={robot_params['speed']}"
                print(f"[Robot Worker]  Wysyłanie konfiguracji: {payload_str}")
                websocket.send(f"params:{payload_str}")
                time.sleep(2.0)
                
                last_activity = time.time()
                
                while True:
                    try:
                        try:
                            command = command_queue.get(timeout=0.1)
                            
                            if command is None:
                                print("[Robot Worker]  Sygnał zakończenia")
                                return
                            
                            print(f"[Robot Worker]  Komenda: {command}")
                            websocket.send(command)
                            last_activity = time.time()
                            
                            if command.startswith("command:"):
                                timeout_counter = 0
                                max_wait = 120  # 2 minuty
                                command_confirmed = False
                                move_completed = False
                                
                                while timeout_counter < max_wait and not move_completed:
                                    try:
                                        response = websocket.recv(timeout=0.2)
                                        
                                        if response:
                                            # Tylko wyświetl istotne odpowiedzi
                                            if "heartbeat" not in response and "pong" not in response:
                                                print(f"[Robot Worker]  Odpowiedź: {response}")
                                            
                                            if "command_received" in response:
                                                command_confirmed = True
                                                print("[Robot Worker]  Komenda przyjęta")
                                            elif "move_complete" in response:
                                                move_completed = True
                                                print("[Robot Worker]  Ruch zakończony")
                                                break
                                            elif "busy" in response:
                                                print("[Robot Worker]  Robot zajęty")
                                                time.sleep(1)
                                            
                                            last_activity = time.time()
                                            
                                    except:
                                        pass  
                                    
                                    timeout_counter += 0.2
                                
                                if not move_completed and timeout_counter >= max_wait:
                                    print("[Robot Worker]  Timeout oczekiwania na zakończenie ruchu")
                            
                        except Empty:
                            try:
                                response = websocket.recv(timeout=0.01)
                                if response:
                                    if "heartbeat" not in response and "pong" not in response:
                                        print(f"[Robot Worker]  Info: {response}")
                                    last_activity = time.time()
                            except:
                                pass
                            
                            if time.time() - last_activity > 10:
                                try:
                                    # Użyj ping WebSocket, nie tekstowy
                                    pong = websocket.ping()
                                    last_activity = time.time()
                                except:
                                    print("[Robot Worker]  Ping failed")
                                    break
                                
                    except (websockets.exceptions.ConnectionClosed, 
                            websockets.exceptions.ConnectionClosedError) as e:
                        print(f"[Robot Worker]  Połączenie zamknięte: {e}")
                        break
                        
        except Exception as e:
            retry_count += 1
            wait_time = min(retry_count * 2, 10)
            print(f"[Robot Worker]  Błąd połączenia ({retry_count}/{max_retries}): {e}")
            
            if retry_count >= max_retries:
                print(f"[Robot Worker]  Przekroczono limit prób")
                break
            
            print(f"[Robot Worker]  Ponowienie za {wait_time}s...")
            time.sleep(wait_time)
    
    print("[Robot Worker]  Wątek robota zakończony")


def find_latest_model_dir(base_dir='trained_models'):
    if not os.path.isdir(base_dir): return None
    all_subdirs = [os.path.join(base_dir, d) for d in os.listdir(base_dir) if os.path.isdir(os.path.join(base_dir, d))]
    if not all_subdirs: return None
    valid_model_dirs = []
    required_files = ['config.json', 'best_model_segment1.pth', 'best_model_segment2.pth', 'x_scaler_segment1.joblib', 'y_scaler_segment1.joblib']
    for d in all_subdirs:
        if all(os.path.exists(os.path.join(d, f)) for f in required_files):
            valid_model_dirs.append(d)
    if not valid_model_dirs: return None
    return max(valid_model_dirs, key=os.path.getmtime)

def analyze_csv_positions(csv_file='nn_robot_data_final_grid2.csv'):
    """Analizuj pozycje HOME z pliku CSV"""
    try:
        import pandas as pd
        data = pd.read_csv(csv_file)
        
        home_condition = (
            (data['motor1_cmd'] == 0) & (data['motor2_cmd'] == 0) & 
            (data['motor3_cmd'] == 0) & (data['motor4_cmd'] == 0) & 
            (data['motor5_cmd'] == 0) & (data['motor6_cmd'] == 0)
        )
        
        home_samples = data[home_condition]
        
        if len(home_samples) == 0:
            print(" Brak pozycji HOME w pliku CSV!")
            return None
        
        print(f"\n ANALIZA POZYCJI HOME Z PLIKU {csv_file}")
        print("="*60)
        print(f"Znaleziono {len(home_samples)} próbek z komendami [0,0,0,0,0,0]:")
        
        positions_mm = []
        for i, row in home_samples.iterrows():
            pos_mm = [row['eff_pos_x']*1000, row['eff_pos_y']*1000, row['eff_pos_z']*1000]
            positions_mm.append(pos_mm)
            print(f"   {len(positions_mm)}. [{pos_mm[0]:6.1f}, {pos_mm[1]:6.1f}, {pos_mm[2]:6.1f}] mm")
        
        positions_array = np.array(positions_mm)
        mean_pos = np.mean(positions_array, axis=0)
        std_pos = np.std(positions_array, axis=0)
        min_pos = np.min(positions_array, axis=0)
        max_pos = np.max(positions_array, axis=0)
        
        print(f"\n STATYSTYKI:")
        print(f"   Średnia:     [{mean_pos[0]:6.1f}, {mean_pos[1]:6.1f}, {mean_pos[2]:6.1f}] mm")
        print(f"   Odchylenie:  [{std_pos[0]:6.1f}, {std_pos[1]:6.1f}, {std_pos[2]:6.1f}] mm")
        print(f"   Min:         [{min_pos[0]:6.1f}, {min_pos[1]:6.1f}, {min_pos[2]:6.1f}] mm")
        print(f"   Max:         [{max_pos[0]:6.1f}, {max_pos[1]:6.1f}, {max_pos[2]:6.1f}] mm")
        
        max_variation = np.max(max_pos - min_pos)
        print(f"   Maksymalna różnica: {max_variation:.1f} mm")
        
        if max_variation > 10:
            print("    UWAGA: Duże różnice między pozycjami HOME!")
        elif max_variation > 5:
            print("    Średnie różnice między pozycjami HOME")
        else:
            print("    Małe różnice - dane wyglądają stabilnie")
        
        return {
            'positions_mm': positions_mm,
            'mean_position': mean_pos,
            'std_position': std_pos,
            'count': len(home_samples)
        }
        
    except Exception as e:
        print(f" Błąd analizy CSV: {e}")
        return None

def setup_transform_adapter():
    """Konfiguruj adapter transformacji"""
    adapter = SimpleTransformAdapter()
    
    calibration_files = [f for f in os.listdir('.') if f.endswith('_transform_calibration.pkl')]
    
    if calibration_files:
        print(f"\nZnaleziono {len(calibration_files)} istniejących kalibracji:")
        for i, f in enumerate(calibration_files):
            print(f"   {i+1}. {f}")
        
        choice = input("\nCzy wczytać istniejącą kalibrację? (y/n): ").lower()
        if choice == 'y':
            if len(calibration_files) == 1:
                selected_file = calibration_files[0]
            else:
                try:
                    idx = int(input("Wybierz numer kalibracji: ")) - 1
                    selected_file = calibration_files[idx]
                except (ValueError, IndexError):
                    print(" Błędny wybór, tworzę nową kalibrację")
                    selected_file = None
            
            if selected_file and adapter.load(selected_file):
                return adapter
    
    print("\n" + "="*60)
    print(" KONFIGURACJA NOWEJ KALIBRACJI")
    print("="*60)
    
    csv_analysis = analyze_csv_positions()
    
    print("\nBędziesz musiał podać pozycje w starym i nowym układzie współrzędnych.")
    print("Można używać 1-5 punktów (więcej = lepsza dokładność).\n")
    
    use_kalman_for_calibration = KALMAN_AVAILABLE
    if use_kalman_for_calibration:
        print(" FILTR KALMANA DOSTĘPNY - będzie używany do precyzyjnych pomiarów kalibracyjnych")
    else:
        print(" Filtr Kalmana niedostępny - używam standardowego pomiaru")
    
    old_positions = []
    new_positions = []
    
    if csv_analysis and csv_analysis['count'] > 0:
        print(f"\n--- WYBÓR POZYCJI HOME Z DANYCH TRENINGOWYCH ---")
        print("Opcje:")
        print("0. Użyj średniej ze wszystkich pozycji HOME")
        
        for i, pos in enumerate(csv_analysis['positions_mm']):
            print(f"{i+1}. [{pos[0]:6.1f}, {pos[1]:6.1f}, {pos[2]:6.1f}] mm")
        
        print("m. Podaj pozycję ręcznie")
        
        choice = input("\nWybierz pozycję HOME (0-m): ").strip().lower()
        
        if choice == '0':
            old_home_mm = csv_analysis['mean_position']
            print(f" Wybrano średnią: [{old_home_mm[0]:6.1f}, {old_home_mm[1]:6.1f}, {old_home_mm[2]:6.1f}] mm")
        elif choice == 'm':
            old_home_mm = None
        else:
            try:
                idx = int(choice) - 1
                if 0 <= idx < len(csv_analysis['positions_mm']):
                    old_home_mm = csv_analysis['positions_mm'][idx]
                    print(f" Wybrano pozycję {idx+1}")
                else:
                    old_home_mm = None
            except ValueError:
                old_home_mm = None
        
        if old_home_mm is not None:
            print(f"\n PRECYZYJNY POMIAR NOWEJ POZYCJI HOME")
            print("="*50)
            print("Teraz ustaw robota w pozycji HOME (0,0,0,0,0,0) w nowym miejscu")
            
            input("\nNaciśnij ENTER gdy robot będzie gotowy do pomiaru...")
            
            if use_kalman_for_calibration:
                print(" Używam zaawansowanego pomiaru z filtrem Kalmana...")
                try:
                    enhanced_vision = EnhancedVisionMeasurement(use_kalman=True)
                    result = enhanced_vision.measure_with_kalman(
                        measurement_time=5.0, 
                        show_preview=True,
                        show_kalman_info=True
                    )
                    if result:
                        new_home_mm = result.position_mm
                        print(f" Pomiar z filtrem Kalmana:")
                        print(f"   Pozycja: [{new_home_mm[0]:.2f}, {new_home_mm[1]:.2f}, {new_home_mm[2]:.2f}] mm")
                        print(f"   Niepewność: {result.uncertainty_mm:.2f} mm")
                        print(f"   Próbek z detekcją: {result.num_samples}")
                    else:
                        print(" Błąd pomiaru z filtrem Kalmana, próbuję standardowy pomiar...")
                        vision = VisionMeasurement(use_kalman=False)
                        new_home_mm = vision.measure_current_position(measurement_time=3.0, show_preview=True)
                except Exception as e:
                    print(f" Błąd z filtrem Kalmana: {e}")
                    print("   Używam standardowego pomiaru...")
                    vision = VisionMeasurement(use_kalman=False)
                    new_home_mm = vision.measure_current_position(measurement_time=3.0, show_preview=True)
            else:
                print(" Używam standardowego pomiaru wizyjnego...")
                vision = VisionMeasurement(use_kalman=False)
                new_home_mm = vision.measure_current_position(measurement_time=3.0, show_preview=True)
            
            if new_home_mm is not None:
                old_positions.append(np.array(old_home_mm) / 1000.0)
                new_positions.append(np.array(new_home_mm) / 1000.0)
                print(f" Pozycja HOME automatycznie zmierzona i dodana")
                
                diff = np.linalg.norm(np.array(new_home_mm) - np.array(old_home_mm))
                print(f"   Różnica między starą a nową pozycją: {diff:.2f} mm")
    
    while len(old_positions) < 5:
        print(f"\n--- PUNKT KALIBRACYJNY {len(old_positions) + 1} ---")
        
        if len(old_positions) == 0:
            print("Pozycja HOME (lub 'q' aby zakończyć bez kalibracji)")
        else:
            print("Pozycja dodatkowa (lub 'q' aby zakończyć)")
            print("Opcje:")
            print("  x,y,z - podaj współrzędne ręcznie")
            print("  measure - zmierz aktualną pozycję robota")
        
        old_input = input(f"Stary układ: ").strip()
        if old_input.lower() == 'q':
            if len(old_positions) > 0:
                break
            else:
                print(" Brak punktów kalibracyjnych!")
                return None
        
        try:
            if old_input.lower() == 'measure':
                print(" Pomiar aktualnej pozycji w STARYM układzie...")
                if use_kalman_for_calibration:
                    try:
                        enhanced_vision = EnhancedVisionMeasurement(use_kalman=True)
                        result = enhanced_vision.measure_with_kalman(measurement_time=3.0, show_preview=True)
                        if result:
                            old_coords_mm = result.position_mm
                        else:
                            raise Exception("Błąd pomiaru Kalmana")
                    except:
                        vision = VisionMeasurement(use_kalman=False)
                        old_coords_mm = vision.measure_current_position(measurement_time=2.0, show_preview=True)
                else:
                    vision = VisionMeasurement(use_kalman=False)
                    old_coords_mm = vision.measure_current_position(measurement_time=2.0, show_preview=True)
                
                if old_coords_mm is None:
                    print(" Nie udało się zmierzyć pozycji!")
                    continue
                old_coords = old_coords_mm.tolist()
            else:
                old_coords = [float(x.strip()) for x in old_input.split(',')]
                if len(old_coords) != 3:
                    raise ValueError("Podaj 3 współrzędne")
            
            print(" Teraz przesuń układ referencyjny i zmierz tę samą pozycję...")
            input("Naciśnij ENTER gdy będzie gotowe...")
            
            if use_kalman_for_calibration:
                try:
                    enhanced_vision = EnhancedVisionMeasurement(use_kalman=True)
                    result = enhanced_vision.measure_with_kalman(measurement_time=3.0, show_preview=True)
                    if result:
                        new_coords = result.position_mm.tolist()
                    else:
                        raise Exception("Błąd pomiaru Kalmana")
                except:
                    vision = VisionMeasurement(use_kalman=False)
                    new_coords_mm = vision.measure_current_position(measurement_time=2.0, show_preview=True)
                    new_coords = new_coords_mm.tolist() if new_coords_mm is not None else None
            else:
                vision = VisionMeasurement(use_kalman=False)
                new_coords_mm = vision.measure_current_position(measurement_time=2.0, show_preview=True)
                new_coords = new_coords_mm.tolist() if new_coords_mm is not None else None
            
            if new_coords is None:
                print(" Nie udało się zmierzyć nowej pozycji!")
                continue
            
            old_positions.append(np.array(old_coords) / 1000.0)
            new_positions.append(np.array(new_coords) / 1000.0)
            
            print(f" Punkt {len(old_positions)} dodany")
            print(f"   Stary: {old_coords}")
            print(f"   Nowy:  {new_coords}")
            
        except ValueError as e:
            print(f" Błąd: {e}. Spróbuj ponownie.")
        except Exception as e:
            print(f" Błąd pomiaru: {e}")
    
    if len(old_positions) == 0:
        print(" Brak punktów kalibracyjnych!")
        return None
    
    print(f"\n Wykonuję kalibrację z {len(old_positions)} punktów...")
    success = adapter.quick_calibrate(old_positions, new_positions)
    
    if success:
        timestamp = time.strftime("%Y%m%d_%H%M%S")
        filename = f"robot_transform_calibration_{timestamp}.pkl"
        adapter.save(filename)
        
        # Pokaż szczegóły kalibracji
        print(f"\n WYNIKI KALIBRACJI:")
        print(f"   Błąd średni: {adapter.calibration_error*1000:.2f} mm")
        if adapter.calibration_error < 0.001:
            print("    DOSKONAŁA dokładność (<1mm)")
        elif adapter.calibration_error < 0.003:
            print("    BARDZO DOBRA dokładność (<3mm)")
        elif adapter.calibration_error < 0.005:
            print("    DOBRA dokładność (<5mm)")
        else:
            print("    Dokładność do poprawy (>5mm)")
        
        return adapter
    else:
        return None


def print_help():
    """Wyświetl pomoc dla komend"""
    print("\n" + "="*60)
    print(" DOSTĘPNE KOMENDY")
    print("="*60)
    print(" STEROWANIE:")
    print("   x,y,z              - ruch do pozycji w domyślnym układzie [mm]")
    print("   old:x,y,z          - ruch do pozycji w STARYM układzie [mm]")
    print("   new:x,y,z          - ruch do pozycji w NOWYM układzie [mm]")
    print("   home               - pozycja HOME (0,0,0,0,0,0)")
    print()
    print(" PODGLĄD I POMIAR:")
    print("   live               - uruchom podgląd na żywo")
    print("   stop               - zatrzymaj podgląd na żywo")
    print("   measure            - jednorazowy pomiar pozycji (bez Kalmana)")
    print("   mode full/single   - przełącz tryb pomiaru (pełna tablica / jeden marker)")
    print()
    print(" TESTY:")
    print("   test repeat        - (Powtarzalność) Testuje powtarzalność dla zadanych pozycji")
    print("   test hysteresis    - (Histereza) Testuje błąd histerezy")
    print("   test drift         - (Dryf) Testuje stabilność pozycji w czasie")
    print("   test workspace     - (Przestrzeń) Skanuje granice przestrzeni roboczej")
    print("   test modes         - (Tryby) Porównuje dokładność trybów pomiaru")
    print("   test quick         - Szybki, predefiniowany test powtarzalności")
    print()
    print(" KALIBRACJA I SYSTEM:")
    print("   cal                - nowa kalibracja transformacji układów")
    print("   status             - pokaż status kalibracji, podglądu i Kalmana")
    print("   analyze            - analizuj pozycje HOME z pliku CSV")
    print("   help               - ta pomoc")
    print("   q / quit / exit    - wyjście")

    if KALMAN_AVAILABLE:
        print()
        print(" FILTR KALMANA:")
        print("   kalman             - jednorazowy pomiar z filtrem Kalmana")
        print("   kalman on/off      - włącz/wyłącz filtr Kalmana dla pomiarów")
        print("   kalman tune        - dostosuj parametry filtru")
        print("   kalman demo        - demonstracja działania filtru Kalmana")
    
def wait_for_robot_ready(command_queue, timeout=30):
    """
    Czeka aż robot będzie gotowy do pracy
    """
    print(" Oczekiwanie na gotowość robota...")
    
    start_time = time.time()
    
    while time.time() - start_time < timeout:
        try:
            command_queue.put("ping:ready_check")
            time.sleep(2)  
            
            command_queue.put("command:0,0,0,0,0,0")
            time.sleep(5)  
            
            print(" Robot gotowy do pracy!")
            return True
            
        except Exception as e:
            print(f" Robot nie gotowy: {e}")
            time.sleep(3)  
    
    print(" Timeout - robot nie odpowiada!")
    return False

def main_control_loop():
    ROBOT_IP = "192.168.1.144"
    ROBOT_PARAMS = {"current": 1400, "microsteps": 16, "accel": 800, "speed": 1500}
    
    print(" Wyszukiwanie najnowszego modelu w folderze 'trained_models'...")
    model_dir = find_latest_model_dir()
    if not model_dir:
        print("\nKRYTYCZNY BŁĄD: Nie znaleziono żadnego kompletnego folderu z modelem.")
        return
    print(f"Znaleziono najnowszy model: '{os.path.basename(model_dir)}'")
    
    try:
        predictor = DualSegmentPredictor(model_dir)
        print(" Model kinematyki odwrotnej załadowany pomyślnie.")
    except Exception as e:
        print(f"BŁĄD: Nie udało się załadować modelu z '{model_dir}'. Powód: {e}")
        return
    
    # Konfiguracja adaptera transformacji
    print("\n" + "="*60)
    print(" KONFIGURACJA ADAPTERA TRANSFORMACJI")
    print("="*60)
    
    adapter = setup_transform_adapter()
    
    if adapter and adapter.is_calibrated:
        print("Adapter transformacji gotowy!")
        use_transform = True
        default_mode = "NOWY"
    else:
        print(" Brak kalibracji - używanie tylko starego układu współrzędnych")
        use_transform = False
        default_mode = "STARY"
        adapter = None
    
    # Konfiguracja filtru Kalmana
    use_kalman = False
    if KALMAN_AVAILABLE:
        print(f"\nFILTR KALMANA DOSTĘPNY")
        choice = input("Czy włączyć filtr Kalmana domyślnie? (y/n): ").lower()
        use_kalman = choice == 'y'
        print(f"Filtr Kalmana: {'WŁĄCZONY' if use_kalman else 'WYŁĄCZONY'}")
    
    live_preview = LiveVisionPreview(adapter, use_kalman=use_kalman)
    
    test_suite = None
    test_vision = None
    if RobotTestSuite is not None:
        test_vision = VisionMeasurement(use_kalman=use_kalman)
        test_suite = RobotTestSuite(
            predictor=predictor,
            command_queue=None,  
            vision_system=test_vision,
            adapter=adapter
        )
        print("System testowy zainicjalizowany")
    
    viz_system = None
    if ScientificVisualizationSystem is not None:
        viz_system = ScientificVisualizationSystem(output_dir='wykresy_praca')
        if os.path.exists('nn_robot_data_final_grid2.csv'):
            viz_system.load_training_data('nn_robot_data_final_grid2.csv')
        print(" System wizualizacji gotowy")
    
    command_queue = Queue()
    
    if test_suite:
        test_suite.command_queue = command_queue
    
    robot_uri = f"ws://{ROBOT_IP}/ws"
    
    print(f"\n Łączenie z robotem: {ROBOT_IP}")
    robot_thread = threading.Thread(
        target=robot_worker,  
        args=(robot_uri, command_queue, ROBOT_PARAMS), 
        daemon=True
    )
    robot_thread.start()
    
    print(" Oczekiwanie na połączenie...")
    if not wait_for_robot_ready(command_queue, timeout=45):
        print(" Robot nie jest gotowy. Sprawdź:")
        print("   - Czy ESP32 jest włączone?")
        print("   - Czy WiFi działa?")  
        print("   - Czy adres IP jest poprawny?")
        input("Naciśnij ENTER aby kontynuować mimo to, lub Ctrl+C aby zakończyć...")
    else:
        print(" Robot gotowy!")
    
    time.sleep(3)
    
    print("\n" + "="*50)
    print(" STEROWANIE ROBOTEM ")
    print("="*50)
    print(f" Tryb domyślny: {default_mode} układ współrzędnych")
    if use_transform:
        print(" Transformacja: WŁĄCZONA")
    else:
        print(" Transformacja: WYŁĄCZONA")
    
    if KALMAN_AVAILABLE:
        print(f" Filtr Kalmana: {'WŁĄCZONY' if use_kalman else 'WYŁĄCZONY'}")
    
    print("\n Wpisz 'help' aby zobaczyć dostępne komendy")
    print(" Wpisz 'live' aby uruchomić podgląd na żywo z kamery")
    
    if test_suite:
        print(" Wpisz 'test help' aby zobaczyć dostępne testy")
    if viz_system:
        print(" Wpisz 'plot help' aby zobaczyć opcje wykresów")
    if KALMAN_AVAILABLE:
        print(" Wpisz 'kalman demo' aby zobaczyć demonstrację filtru")
    
    try:
        while True:
            try:
                if use_transform:
                    prompt = f"[{default_mode}] Podaj cel > "
                else:
                    prompt = "[STARY] Podaj cel > "
                    
                user_input = input(prompt).strip()
                
                if user_input.lower() in ['q', 'quit', 'exit']:
                    live_preview.stop_preview()
                    command_queue.put(None)
                    robot_thread.join(timeout=2)
                    break
                
                elif user_input.lower() == 'help':
                    print_help()
                    continue
                
                elif user_input.lower() == 'live':
                    print(" Uruchamianie podglądu na żywo...")
                    live_preview.start_preview()
                    continue
                
                elif user_input.lower() == 'stop':
                    live_preview.stop_preview()
                    continue
                
                elif user_input.lower() == 'home':
                    command_queue.put("command:0,0,0,0,0,0")
                    print(" Wysłano komendę HOME.")
                    if live_preview.is_running:
                        csv_analysis = analyze_csv_positions()
                        if csv_analysis and len(csv_analysis['positions_mm']) > 0:
                            home_pos = csv_analysis['positions_mm'][0]
                            live_preview.set_target_position(home_pos, coordinate_system='OLD')
                    continue
                
                elif user_input.lower() == 'cal':
                    print("\n Tworzenie nowej kalibracji...")
                    was_running = live_preview.is_running
                    if was_running:
                        live_preview.stop_preview()
                    
                    adapter = setup_transform_adapter()
                    if adapter and adapter.is_calibrated:
                        use_transform = True
                        default_mode = "NOWY"
                        live_preview.adapter = adapter
                        print(" Nowa kalibracja gotowa!")
                        
                        if was_running:
                            live_preview.start_preview()
                    continue
                
                elif user_input.lower() == 'status':
                    if adapter and adapter.is_calibrated:
                        print(f"\n Status kalibracji: AKTYWNA")
                        print(f"   Błąd transformacji: {adapter.calibration_error*1000:.2f}mm")
                        print(f"   Punktów kalibracyjnych: {len(adapter.calibration_points.get('old_positions', []))}")
                    else:
                        print(f"\n Status kalibracji: BRAK")
                    
                    if live_preview.is_running:
                        print(f" Podgląd na żywo: WŁĄCZONY")
                    else:
                        print(f" Podgląd na żywo: WYŁĄCZONY")
                    
                    if KALMAN_AVAILABLE:
                        print(f" Filtr Kalmana: {'WŁĄCZONY' if use_kalman else 'WYŁĄCZONY'}")
                    continue
                
                elif user_input.lower() == 'analyze':
                    print("\n ANALIZA PLIKU CSV:")
                    analyze_csv_positions()
                    continue
                
                elif user_input.lower() == 'measure':
                    print("\n POMIAR AKTUALNEJ POZYCJI:")
                    vision = VisionMeasurement(use_kalman=False)
                    current_pos_mm = vision.measure_current_position(measurement_time=3.0, show_preview=True)
                    if current_pos_mm is not None:
                        print(f"Aktualna pozycja: [{current_pos_mm[0]:.1f}, {current_pos_mm[1]:.1f}, {current_pos_mm[2]:.1f}] mm")
                    continue
                
                # ===== KOMENDY FILTRU KALMANA =====
                elif KALMAN_AVAILABLE and user_input.lower() == 'kalman':
                    print("\n POMIAR Z FILTREM KALMANA:")
                    vision = VisionMeasurement(use_kalman=True)
                    current_pos_mm = vision.measure_current_position(measurement_time=5.0, show_preview=True, use_kalman_override=True)
                    if current_pos_mm is not None:
                        print(f"Pozycja z filtrem Kalmana: [{current_pos_mm[0]:.1f}, {current_pos_mm[1]:.1f}, {current_pos_mm[2]:.1f}] mm")
                    continue
                
                elif KALMAN_AVAILABLE and user_input.lower() == 'kalman on':
                    use_kalman = True
                    if live_preview.is_running:
                        live_preview.use_kalman = True
                    if test_vision:
                        test_vision.use_kalman = True
                    print(" Filtr Kalmana WŁĄCZONY globalnie")
                    continue
                
                elif KALMAN_AVAILABLE and user_input.lower() == 'kalman off':
                    use_kalman = False
                    if live_preview.is_running:
                        live_preview.use_kalman = False
                    if test_vision:
                        test_vision.use_kalman = False
                    print(" Filtr Kalmana WYŁĄCZONY globalnie")
                    continue
                
                elif KALMAN_AVAILABLE and user_input.lower() == 'kalman reset':
                    if test_vision:
                        test_vision.reset_kalman()
                    if live_preview.kalman:
                        live_preview.kalman.reset()
                    print(" Filtr Kalmana zresetowany")
                    continue
                
                elif KALMAN_AVAILABLE and user_input.lower() == 'kalman tune':
                    print("\n DOSTRAJANIE PARAMETRÓW FILTRU KALMANA:")
                    print("Obecne wartości domyślne:")
                    print("  - Szum procesu: 0.3 (mniejszy = bardziej wygładzony)")
                    print("  - Szum pomiaru: 2.0 mm (większy = bardziej wygładzony)")
                    
                    try:
                        process_input = input("Nowy szum procesu (Enter = bez zmiany): ").strip()
                        measurement_input = input("Nowy szum pomiaru (Enter = bez zmiany): ").strip()
                        
                        process_noise = float(process_input) if process_input else None
                        measurement_noise = float(measurement_input) if measurement_input else None
                        
                        if test_vision:
                            test_vision.set_kalman_parameters(process_noise, measurement_noise)
                        
                        print(" Parametry zaktualizowane!")
                        
                    except ValueError:
                        print(" Błędne wartości!")
                    continue
                
                elif KALMAN_AVAILABLE and user_input.lower() == 'kalman demo':
                    print("\n DEMONSTRACJA FILTRU KALMANA:")
                    enhanced_vision = EnhancedVisionMeasurement(use_kalman=True)
                    
                    print(" Test standardowy (5s):")
                    enhanced_vision.measure_with_kalman(measurement_time=5.0, show_preview=True)
                    
                    input("\nNaciśnij ENTER dla testu z większym wygładzeniem...")
                    print(" Test z większym wygładzeniem:")
                    enhanced_vision.set_kalman_parameters(process_noise=0.1, measurement_noise=5.0)
                    enhanced_vision.measure_with_kalman(measurement_time=3.0, show_preview=True)
                    
                    continue
                

                def _get_interactive_positions(prompt_message):
                    positions = []
                    print(prompt_message)
                    print("  Wpisz 'q' lub 'koniec', aby zakończyć dodawanie.")
                    while True:
                        pos_input = input(f"  Pozycja #{len(positions) + 1} > ").strip().lower()
                        if pos_input in ['q', 'koniec', 'stop']:
                            break
                        try:
                            coords = [float(c.strip()) for c in pos_input.split(',')]
                            if len(coords) != 3:
                                print("   Błąd: Podaj dokładnie trzy współrzędne (x,y,z).")
                                continue
                            positions.append(coords)
                            print(f"   Dodano pozycję: {coords}")
                        except ValueError:
                            print("   Błąd: Nieprawidłowy format. Użyj cyfr i przecinków, np. -90, 0, -120.")
                    return positions

                if test_suite and user_input.lower().startswith('test'):
                    command = user_input.lower()
                    
                    if command == 'test repeat':
                        print("\n TEST POWTARZALNOŚCI")
                        try:
                            num_cycles_str = input("  Podaj liczbę cykli na pozycję (domyślnie 5): ").strip()
                            num_cycles = int(num_cycles_str) if num_cycles_str else 5
                            
                            positions = _get_interactive_positions("  Wprowadź pozycje testowe (x,y,z w mm):")
                            if not positions:
                                print("   Anulowano test - nie dodano pozycji.")
                                continue
                            
                            print(f"\n  Rozpoczynam test dla {len(positions)} pozycji, {num_cycles} cykli każda...")
                            test_suite.test_repeatability(target_positions_mm=positions, num_cycles=num_cycles, settle_time=2.0, show_preview=True)
                            print("\n Test powtarzalności zakończony!")
                        except Exception as e:
                            print(f"   Błąd podczas testu: {e}")
                        continue

                    elif command == 'test hysteresis':
                        print("\n TEST HISTEREZY")
                        try:
                            dist_str = input("  Podaj odległość podejścia [mm] (domyślnie 25): ").strip()
                            distance = int(dist_str) if dist_str else 25

                            positions = _get_interactive_positions("  Wprowadź pozycje do testu histerezy:")
                            if not positions:
                                print("   Anulowano test - nie dodano pozycji.")
                                continue
                            
                            test_suite.test_hysteresis(test_positions_mm=positions, approach_distance=distance, settle_time=3.0)
                            print("\n Test histerezy zakończony!")
                        except Exception as e:
                            print(f"   Błąd podczas testu: {e}")
                        continue

                    elif command == 'test drift':
                        print("\n TEST DRYFU POZYCJI")
                        try:
                            duration_str = input("  Podaj czas trwania testu w MINUTACH (domyślnie 5): ").strip()
                            duration = int(duration_str) if duration_str else 5
                            interval_str = input("  Podaj interwał próbkowania w SEKUNDACH (domyślnie 20): ").strip()
                            interval = int(interval_str) if interval_str else 20
                            
                            position_to_test = None
                            print("  Wprowadź jedną pozycję do monitorowania:")
                            while not position_to_test:
                                pos_input = input(f"  Pozycja > ").strip().lower()
                                try:
                                    coords = [float(c.strip()) for c in pos_input.split(',')]
                                    if len(coords) != 3:
                                        print("   Błąd: Podaj dokładnie trzy współrzędne (x,y,z).")
                                        continue
                                    position_to_test = coords
                                    print(f"   Wybrano pozycję: {position_to_test}")
                                except ValueError:
                                    print("   Błąd: Nieprawidłowy format. Użyj cyfr i przecinków.")

                            test_suite.test_position_drift(test_position_mm=position_to_test, duration_minutes=duration, sample_interval=interval)
                            print("\n Test dryfu zakończony!")
                        except Exception as e:
                            print(f"   Błąd podczas testu: {e}")
                        continue

                    elif command == 'test workspace':
                        print("\n TEST PRZESTRZENI ROBOCZEJ")
                        print("   UWAGA: Ten test może być długotrwały!")
                        try:
                            grid_str = input("  Podaj liczbę punktów siatki XY (domyślnie 3): ").strip()
                            grid = int(grid_str) if grid_str else 3
                            z_str = input("  Podaj liczbę poziomów Z (domyślnie 2): ").strip()
                            z_levels = int(z_str) if z_str else 2
                            
                            test_suite.test_workspace_boundaries(grid_points=grid, z_levels=z_levels)
                            print("\n Test przestrzeni roboczej zakończony!")
                        except Exception as e:
                            print(f"   Błąd podczas testu: {e}")
                        continue
                    
                    elif command == 'test modes':
                        print("\n TEST PORÓWNANIA TRYBÓW POMIARU")
                        try:
                            samples_str = input("  Podaj liczbę próbek na pozycję (domyślnie 15): ").strip()
                            samples = int(samples_str) if samples_str else 15

                            positions = _get_interactive_positions("  Wprowadź pozycje do porównania trybów:")
                            if not positions:
                                print("   Anulowano test - nie dodano pozycji.")
                                continue

                            test_suite.test_measurement_modes_comparison(test_positions_mm=positions, num_samples=samples)
                            print("\n Test porównania trybów zakończony!")
                        except Exception as e:
                            print(f"   Błąd podczas testu: {e}")
                        continue

                    elif command == 'test quick':
                        print("\n SZYBKI TEST PODSTAWOWY")
                        test_suite.test_repeatability(
                            target_positions_mm=[[-90, 0, -120], [-100, 50, -150]],
                            num_cycles=3, settle_time=2.0, show_preview=True
                        )
                        print("\n Szybki test zakończony!")
                        continue
                        
                    elif command == 'test help':
                        print_help()
                        continue

                elif test_suite and user_input.lower().startswith('mode'):
                    parts = user_input.lower().split()
                    if len(parts) > 1:
                        mode = parts[1]
                        if mode == 'full':
                            test_suite.set_reference_mode(use_single_marker=False)
                        elif mode == 'single':
                            marker_id_str = input("  Podaj ID markera bazowego (domyślnie 0): ").strip()
                            marker_id = int(marker_id_str) if marker_id_str else 0
                            test_suite.set_reference_mode(use_single_marker=True, marker_id=marker_id)
                        else:
                            print(f"   Nieznany tryb: {mode}. Dostępne: full, single.")
                    else:
                        print("  Podaj tryb: 'mode full' lub 'mode single'")
                    continue
                
                elif viz_system and user_input.lower() == 'plot help':
                    print("\n" + "="*60)
                    print(" SYSTEM WIZUALIZACJI - KOMENDY")
                    print("="*60)
                    print(" plot all           - generuj wszystkie dostępne wykresy")
                    print(" plot training      - wykresy danych treningowych")
                    continue
                
                elif viz_system and user_input.lower() == 'plot all':
                    print("\n GENEROWANIE WSZYSTKICH WYKRESÓW")
                    print("To może potrwać kilka minut...")
                    
                    if test_suite:
                        viz_system.generate_all_plots(test_results=test_suite.test_results)
                    else:
                        viz_system.generate_all_plots(test_results={})
                    
                    print("\n Wykresy gotowe!")
                    print(f"   Folder: {viz_system.output_dir}/")
                    continue
                
                else:
                    if user_input.startswith('old:'):
                        coords_str = user_input[4:].strip()
                        use_transform_for_this = False
                        coord_type = "STARY układ"
                        target_coord_system = 'OLD'
                    elif user_input.startswith('new:'):
                        coords_str = user_input[4:].strip()
                        use_transform_for_this = True and use_transform
                        coord_type = "NOWY układ"
                        target_coord_system = 'NEW'
                    else:
                        coords_str = user_input
                        use_transform_for_this = use_transform
                        coord_type = f"{default_mode} układ"
                        target_coord_system = 'NEW' if default_mode == "NOWY" else 'OLD'
                    
                    coords = [float(c.strip()) for c in coords_str.split(',')]
                    if len(coords) != 3:
                        raise ValueError("Należy podać dokładnie trzy współrzędne.")
                    
                    pos_mm = coords
                    
                    # Przewidywanie komend
                    if use_transform_for_this and adapter:
                        pos_m = np.array(pos_mm) / 1000.0
                        old_pos_m = adapter.transform_new_to_old(pos_m)
                        old_pos_mm = old_pos_m * 1000.0
                        motor_commands = predictor.predict(old_pos_mm)
                        print(f"Transformacja: {pos_mm} -> {old_pos_mm.tolist()}")
                    else:
                        motor_commands = predictor.predict(pos_mm)
                    
                    if live_preview.is_running:
                        live_preview.set_target_position(pos_mm, coordinate_system=target_coord_system)
                    
                    motor_commands_int = np.rint(motor_commands).astype(int)
                    command_payload = ",".join(map(str, motor_commands_int))
                    command_string = f"command:{command_payload}"
                    command_queue.put(command_string)
                    
                    print(f"{coord_type}: {pos_mm} [mm] -> Silniki: {motor_commands_int.tolist()} [°]")
                    
                    if live_preview.is_running:
                        print("Sprawdź podgląd na żywo - zobaczysz cel i aktualną pozycję!")
                
            except ValueError as e:
                print(f" Błędne dane wejściowe: {e}. Spróbuj ponownie.")
            except Exception as e:
                print(f" Wystąpił nieoczekiwany błąd: {e}")
    
    finally:
        live_preview.stop_preview()
    
    print("Program zakończył działanie.")

if __name__ == "__main__":
    main_control_loop()