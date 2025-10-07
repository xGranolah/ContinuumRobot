#!/usr/bin/env python3

import numpy as np
import cv2
import cv2.aruco as aruco
import time
from dataclasses import dataclass
from typing import Optional, Tuple, List

class KalmanFilter3D:

    def __init__(self, dt: float = 0.1, process_noise: float = 1.0e-3, measurement_noise: float = 1.0e-2):
        self.dt = dt
        self.kf = cv2.KalmanFilter(6, 3)

        self.kf.transitionMatrix = np.array([
            [1, 0, 0, dt, 0, 0],
            [0, 1, 0, 0, dt, 0],
            [0, 0, 1, 0, 0, dt],
            [0, 0, 0, 1, 0, 0],
            [0, 0, 0, 0, 1, 0],
            [0, 0, 0, 0, 0, 1]
        ], np.float32)

        self.kf.measurementMatrix = np.array([
            [1, 0, 0, 0, 0, 0],
            [0, 1, 0, 0, 0, 0],
            [0, 0, 1, 0, 0, 0]
        ], np.float32)

        self.kf.processNoiseCov = np.eye(6, dtype=np.float32) * float(process_noise)
        self.kf.measurementNoiseCov = np.eye(3, dtype=np.float32) * float(measurement_noise)
        self.kf.errorCovPost = np.eye(6, dtype=np.float32) * 1.0

        self.kf.statePost = np.zeros(6, dtype=np.float32).reshape(-1, 1)
        self.initialized = False

        self.innovation_history = []

        print(f"[Kalman] Inicjalizacja: dt={dt}, proc_noise={process_noise}, meas_noise={measurement_noise}")

    def set_parameters(self, process_noise: Optional[float] = None, measurement_noise: Optional[float] = None):
        if process_noise is not None:
            self.kf.processNoiseCov = np.eye(6, dtype=np.float32) * float(process_noise)
            print(f"[Kalman] Szum procesu: {process_noise}")

        if measurement_noise is not None:
            self.kf.measurementNoiseCov = np.eye(3, dtype=np.float32) * float(measurement_noise)
            print(f"[Kalman] Szum pomiaru: {measurement_noise}")

    def update_dt(self, new_dt: float):
        self.dt = new_dt
        self.kf.transitionMatrix[0, 3] = new_dt
        self.kf.transitionMatrix[1, 4] = new_dt
        self.kf.transitionMatrix[2, 5] = new_dt

    def predict(self) -> np.ndarray:
        return self.kf.predict()[:3].flatten()

    def update(self, measurement: np.ndarray) -> np.ndarray:
        if not self.initialized:
            self.kf.statePost[:3] = measurement.reshape(3, 1)
            self.kf.errorCovPost = np.eye(6, dtype=np.float32) * 1.0
            self.initialized = True
            return measurement.copy()

        predicted_pos = self.kf.statePost[:3].flatten()
        innovation = np.linalg.norm(measurement - predicted_pos)
        self.innovation_history.append(innovation)

        if len(self.innovation_history) > 100:
            self.innovation_history = self.innovation_history[-100:]

        measurement_mm = measurement.reshape(3, 1).astype(np.float32)
        filtered_state = self.kf.correct(measurement_mm)
        return filtered_state[:3].flatten()

    @property
    def state(self):
        return self.kf.statePost.flatten()

    def get_velocity(self) -> np.ndarray:
        return self.state[3:6].copy()

    def get_uncertainty(self) -> float:
        return np.sqrt(np.mean(np.diag(self.kf.errorCovPost[:3, :3])))

    def reset(self, position: Optional[np.ndarray] = None):
        self.kf.statePost = np.zeros(6, dtype=np.float32).reshape(-1, 1)
        if position is not None:
            self.kf.statePost[:3] = position.reshape(3, 1)
        self.kf.errorCovPost = np.eye(6, dtype=np.float32) * 1.0
        self.initialized = False
        self.innovation_history = []

@dataclass
class MeasurementResult:
    position_mm: np.ndarray
    raw_position_mm: np.ndarray
    filtered: bool
    uncertainty_mm: float
    num_samples: int
    timestamp: float
    detected: bool


class EnhancedVisionMeasurement:

    def __init__(self, use_kalman: bool = True):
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
            print("Kalibracja kamery wczytana")
        except Exception as e:
            print(f"Blad wczytywania kalibracji kamery: {e}")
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

        self.use_kalman = use_kalman
        self.kalman = KalmanFilter3D(
            dt=0.1,
            process_noise=1.0e-3,
            measurement_noise=1.0e-2
        ) if use_kalman else None

        self.measurement_stats = {
            'total_measurements': 0,
            'successful_detections': 0,
            'kalman_predictions': 0,
            'max_innovation': 0,
            'avg_uncertainty': []
        }

        self.cap = None

    def vecs_to_transform_matrix(self, rvec, tvec):
        T = np.identity(4)
        R, _ = cv2.Rodrigues(rvec)
        T[:3, :3] = R
        T[:3, 3] = tvec.flatten()
        return T

    def measure_single_frame(self, frame: np.ndarray) -> Optional[np.ndarray]:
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

        position = T_board_to_effector[:3, 3] * 1000.0
        return position

    def measure_with_kalman(self,
                           measurement_time: float = 3.0,
                           show_preview: bool = True,
                           show_kalman_info: bool = True) -> Optional[MeasurementResult]:
        if self.camera_matrix is None:
            print("Brak kalibracji kamery!")
            return None

        self.cap = cv2.VideoCapture(self.CAMERA_SOURCE, cv2.CAP_MSMF)
        if not self.cap.isOpened():
            print("Nie mozna otworzyc kamery!")
            return None

        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.DESIRED_WIDTH)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.DESIRED_HEIGHT)

        print(f"Pomiar z dzialajacym filtrem Kalmana przez {measurement_time}s...")

        raw_measurements = []
        filtered_positions = []
        start_time = time.time()
        last_time = start_time

        while time.time() - start_time < measurement_time:
            current_time = time.time()
            dt = current_time - last_time
            last_time = current_time

            ret, frame = self.cap.read()
            if not ret:
                continue

            if self.kalman and dt > 0.001:
                self.kalman.update_dt(dt)

            if self.kalman and self.kalman.initialized:
                predicted_pos = self.kalman.predict()
                self.measurement_stats['kalman_predictions'] += 1

            measured_pos = self.measure_single_frame(frame)

            if measured_pos is not None:
                raw_measurements.append(measured_pos)
                self.measurement_stats['successful_detections'] += 1

                if self.kalman:
                    filtered_pos = self.kalman.update(measured_pos)
                    filtered_positions.append(filtered_pos)

                    if show_preview:
                        self._draw_simple_visualization(frame, measured_pos, filtered_pos)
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
                        cv2.putText(frame, 'NO DETECTION - Using prediction',
                                  (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 165, 0), 2)
                        cv2.putText(frame, f'Predicted: [{predicted_pos[0]:.1f}, {predicted_pos[1]:.1f}, {predicted_pos[2]:.1f}]mm',
                                  (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 165, 0), 2)

            self.measurement_stats['total_measurements'] += 1

            if show_preview:
                remaining = measurement_time - (time.time() - start_time)
                cv2.putText(frame, f'Time: {remaining:.1f}s',
                          (10, frame.shape[0] - 20),
                          cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

                cv2.imshow('Working Kalman Filter', frame)
                if cv2.waitKey(1) & 0xFF == ord('q'):
                    break

            time.sleep(0.01)

        self.cap.release()
        if show_preview:
            cv2.destroyAllWindows()

        if len(filtered_positions) == 0:
            print("Brak pomiarow!")
            return None

        if self.kalman:
            final_position = filtered_positions[-1]
            final_uncertainty = self.kalman.get_uncertainty()
            final_velocity = self.kalman.get_velocity()
        else:
            final_position = np.mean(filtered_positions, axis=0)
            final_uncertainty = np.std(filtered_positions) if len(filtered_positions) > 1 else 0
            final_velocity = np.zeros(3)

        raw_position = np.mean(raw_measurements, axis=0) if raw_measurements else final_position

        result = MeasurementResult(
            position_mm=final_position,
            raw_position_mm=raw_position,
            filtered=self.use_kalman,
            uncertainty_mm=final_uncertainty,
            num_samples=len(raw_measurements),
            timestamp=time.time(),
            detected=len(raw_measurements) > 0
        )

        print(f"\nWYNIKI POMIARU (dzialajacy filtr):")
        print(f"Pozycja finalna: [{final_position[0]:.1f}, {final_position[1]:.1f}, {final_position[2]:.1f}] mm")

        if self.kalman:
            print(f"Filtr Kalmana:")
            print(f"   - Niepewnosc: {final_uncertainty:.2f} mm")
            print(f"   - Predkosc: [{final_velocity[0]:.1f}, {final_velocity[1]:.1f}, {final_velocity[2]:.1f}] mm/s")

            if self.kalman.innovation_history:
                print(f"   - Innowacje: max={np.max(self.kalman.innovation_history):.1f}mm, "
                      f"avg={np.mean(self.kalman.innovation_history):.1f}mm")

            if raw_measurements:
                diff = np.linalg.norm(final_position - raw_position)
                print(f"   - Roznica surowy vs filtrowany: {diff:.2f} mm")

        print(f"Statystyki:")
        print(f"   - Probek z detekcja: {len(raw_measurements)}/{self.measurement_stats['total_measurements']}")
        print(f"   - Predykcji Kalmana: {self.measurement_stats['kalman_predictions']}")

        return result

    def _draw_simple_visualization(self, frame, measured, filtered):
        COLOR_MEASURED = (0, 255, 0)
        COLOR_FILTERED = (255, 0, 255)

        y_offset = 30

        cv2.putText(frame, f'Raw: [{measured[0]:.1f}, {measured[1]:.1f}, {measured[2]:.1f}] mm',
                   (10, y_offset), cv2.FONT_HERSHEY_SIMPLEX, 0.6, COLOR_MEASURED, 2)
        y_offset += 25

        cv2.putText(frame, f'Kalman: [{filtered[0]:.1f}, {filtered[1]:.1f}, {filtered[2]:.1f}] mm',
                   (10, y_offset), cv2.FONT_HERSHEY_SIMPLEX, 0.6, COLOR_FILTERED, 2)
        y_offset += 25

        if self.kalman:
            uncertainty = self.kalman.get_uncertainty()
            cv2.putText(frame, f'Uncertainty: {uncertainty:.2f} mm',
                       (10, y_offset), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 1)
            y_offset += 25

            velocity = self.kalman.get_velocity()
            speed = np.linalg.norm(velocity)
            cv2.putText(frame, f'Speed: {speed:.1f} mm/s',
                       (10, y_offset), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 1)

    def reset_kalman(self, initial_position: Optional[np.ndarray] = None):
        if self.kalman:
            self.kalman.reset(initial_position)
            print("Filtr Kalmana zresetowany")

    def set_kalman_parameters(self, process_noise: float = None, measurement_noise: float = None):
        if not self.kalman:
            return

        self.kalman.set_parameters(process_noise, measurement_noise)

def demo_working_kalman_filter():

    print("\n" + "="*60)
    print(" DEMONSTRACJA DZIALAJACEGO FILTRA KALMANA")
    print("="*60)

    vision = EnhancedVisionMeasurement(use_kalman=True)

    print("\n1 POMIAR Z DZIALAJACYMI PARAMETRAMI:")
    result = vision.measure_with_kalman(measurement_time=5.0, show_preview=True)

    if result:
        print(f"\nPozycja koncowa: {result.position_mm}")
        print(f"   Niepewnosc: {result.uncertainty_mm:.2f} mm")

        print("\n2 TEST RESPONSYWNOSCI (wyzszy process_noise):")
        vision.set_kalman_parameters(process_noise=1.0e-2, measurement_noise=1.0e-2)
        result2 = vision.measure_with_kalman(measurement_time=3.0, show_preview=True)

        print("\n3 TEST STABILNOSCI (nizszy process_noise):")
        vision.set_kalman_parameters(process_noise=1.0e-4, measurement_noise=1.0e-2)
        result3 = vision.measure_with_kalman(measurement_time=3.0, show_preview=True)

    print("\nDemonstracja zakonczona!")


if __name__ == "__main__":
    demo_working_kalman_filter()
