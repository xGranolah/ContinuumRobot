#!/usr/bin/env python3
"""
robot_testing.py
"""

import numpy as np
import cv2
import cv2.aruco as aruco
import time
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from datetime import datetime
import pandas as pd

class RobotTestSuite:

    
    """Kompleksowy zestaw testów dla robota continuum"""
    
    def __init__(self, predictor, command_queue, vision_system, adapter=None):
        self.predictor = predictor
        self.command_queue = command_queue
        self.vision = vision_system
        self.adapter = adapter
        self.test_results = {}
        
        # Opcja wyboru układu odniesienia
        self.use_single_marker = False
        self.reference_marker_id = 0  # ID markera używanego jako baza
        self.single_marker_size = 0.035  # Rozmiar markera bazowego w metrach
        
    def set_reference_mode(self, use_single_marker=False, marker_id=0):
        """
        Przełącz między pełną tablicą ChArUco a pojedynczym markerem jako bazą
        
        Args:
            use_single_marker: True = pojedynczy marker, False = pełna tablica
            marker_id: ID markera do użycia jako baza (jeśli use_single_marker=True)
        """
        self.use_single_marker = use_single_marker
        self.reference_marker_id = marker_id
        
        if use_single_marker:
            print(f" Przełączono na pojedynczy marker (ID={marker_id}) jako układ odniesienia")
        else:
            print(" Przełączono na pełną tablicę ChArUco jako układ odniesienia")
    
    def measure_position_with_mode(self, measurement_time=2.0, show_preview=False):
        """
        Zmierz pozycję używając wybranego trybu odniesienia
        
        Returns:
            dict z kluczami 'position_mm', 'std_mm', 'num_samples', 'mode'
        """
        if self.vision.camera_matrix is None:
            print(" Brak kalibracji kamery!")
            return None
        
        cap = cv2.VideoCapture(self.vision.CAMERA_SOURCE, cv2.CAP_MSMF)
        if not cap.isOpened():
            return None
        
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.vision.DESIRED_WIDTH)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.vision.DESIRED_HEIGHT)
        
        measurements = []
        start_time = time.time()
        
        while time.time() - start_time < measurement_time:
            ret, frame = cap.read()
            if not ret:
                continue
            
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            corners, ids, _ = self.vision.detector.detectMarkers(frame)
            
            if ids is None:
                continue
            
            position = None
            
            if self.use_single_marker:
                # Tryb pojedynczego markera
                ref_indices = np.where(ids.flatten() == self.reference_marker_id)[0]
                if len(ref_indices) > 0:
                    # Znaleziono marker bazowy
                    ref_idx = ref_indices[0]
                    rvec_ref, tvec_ref, _ = aruco.estimatePoseSingleMarkers(
                        corners[ref_idx], self.single_marker_size,
                        self.vision.camera_matrix, self.vision.dist_coeffs
                    )
                    
                    if rvec_ref is not None:
                        T_cam_to_ref = self.vision.vecs_to_transform_matrix(rvec_ref[0], tvec_ref[0])
                        
                        # Szukaj markera końcówki
                        eff_indices = np.where(ids.flatten() == self.vision.END_EFFECTOR_MARKER_ID)[0]
                        if len(eff_indices) > 0:
                            eff_idx = eff_indices[0]
                            rvec_eff, tvec_eff, _ = aruco.estimatePoseSingleMarkers(
                                corners[eff_idx], self.vision.MARKER_SIZE_METERS,
                                self.vision.camera_matrix, self.vision.dist_coeffs
                            )
                            
                            if rvec_eff is not None:
                                T_cam_to_eff = self.vision.vecs_to_transform_matrix(rvec_eff[0], tvec_eff[0])
                                T_ref_to_eff = np.linalg.inv(T_cam_to_ref) @ T_cam_to_eff
                                position = T_ref_to_eff[:3, 3]
                                
                                if show_preview:
                                    cv2.drawFrameAxes(frame, self.vision.camera_matrix, 
                                                    self.vision.dist_coeffs,
                                                    rvec_ref[0], tvec_ref[0], 0.03)
                                    cv2.drawFrameAxes(frame, self.vision.camera_matrix,
                                                    self.vision.dist_coeffs,
                                                    rvec_eff[0], tvec_eff[0], 0.02)
                                    cv2.putText(frame, f'Mode: Single Marker {self.reference_marker_id}',
                                              (10, 90), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 0, 255), 2)
            
            else:
                # Tryb pełnej tablicy ChArUco
                ret_charuco, charuco_corners, charuco_ids = aruco.interpolateCornersCharuco(
                    corners, ids, gray, self.vision.charuco_board
                )
                
                if ret_charuco and len(charuco_corners) > 4:
                    retval, rvec_board, tvec_board = aruco.estimatePoseCharucoBoard(
                        charuco_corners, charuco_ids, self.vision.charuco_board,
                        self.vision.camera_matrix, self.vision.dist_coeffs, None, None
                    )
                    
                    if retval:
                        T_cam_to_board = self.vision.vecs_to_transform_matrix(rvec_board, tvec_board)
                        
                        eff_indices = np.where(ids.flatten() == self.vision.END_EFFECTOR_MARKER_ID)[0]
                        if len(eff_indices) > 0:
                            eff_idx = eff_indices[0]
                            rvec_eff, tvec_eff, _ = aruco.estimatePoseSingleMarkers(
                                corners[eff_idx], self.vision.MARKER_SIZE_METERS,
                                self.vision.camera_matrix, self.vision.dist_coeffs
                            )
                            
                            if rvec_eff is not None:
                                T_cam_to_eff = self.vision.vecs_to_transform_matrix(rvec_eff[0], tvec_eff[0])
                                T_board_to_eff = np.linalg.inv(T_cam_to_board) @ T_cam_to_eff
                                position = T_board_to_eff[:3, 3]
                                
                                if show_preview:
                                    cv2.drawFrameAxes(frame, self.vision.camera_matrix,
                                                    self.vision.dist_coeffs,
                                                    rvec_board, tvec_board, 0.05)
                                    cv2.drawFrameAxes(frame, self.vision.camera_matrix,
                                                    self.vision.dist_coeffs,
                                                    rvec_eff[0], tvec_eff[0], 0.02)
                                    cv2.putText(frame, 'Mode: Full ChArUco Board',
                                              (10, 90), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
            
            if position is not None:
                measurements.append(position)
                
                if show_preview:
                    pos_mm = position * 1000
                    cv2.putText(frame, f'Pos: [{pos_mm[0]:.1f}, {pos_mm[1]:.1f}, {pos_mm[2]:.1f}]mm',
                              (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
                    cv2.putText(frame, f'Samples: {len(measurements)}',
                              (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            
            if show_preview:
                cv2.imshow('Test Measurement', frame)
                if cv2.waitKey(1) & 0xFF == ord('q'):
                    break
            
            time.sleep(0.05)
        
        cap.release()
        if show_preview:
            cv2.destroyAllWindows()
        
        if len(measurements) < 3:
            return None
        
        measurements_mm = np.array(measurements) * 1000
        mean_pos = np.mean(measurements_mm, axis=0)
        std_pos = np.std(measurements_mm, axis=0)
        
        return {
            'position_mm': mean_pos,
            'std_mm': std_pos,
            'num_samples': len(measurements),
            'mode': 'single_marker' if self.use_single_marker else 'full_board'
        }
    

    def test_repeatability(self, target_positions_mm, num_cycles=10, settle_time=3.0, show_preview=False):
        """
        ZASTĄP tę metodę w klasie RobotTestSuite w robot_testing.py (około linii 150-250)
        
        Test powtarzalności pozycjonowania - ULEPSZONA WERSJA
        """
        print("\n" + "="*60)
        print(" STABILNY TEST POWTARZALNOŚCI POZYCJONOWANIA")
        print("="*60)
        print(f"Pozycji do testu: {len(target_positions_mm)}")
        print(f"Cykli na pozycję: {num_cycles}")
        print(f"Tryb pomiaru: {'Pojedynczy marker' if self.use_single_marker else 'Pełna tablica'}")
        print(f"Zwiększone opóźnienia dla stabilności")
        
        results = {
            'positions': [],
            'measurements': [],
            'errors': [],
            'stats': {},
            'failed_measurements': 0
        }
        
        # Test połączenia przed rozpoczęciem
        print("\n Sprawdzanie połączenia z robotem...")
        try:
            self.command_queue.put("ping:test_start")
            time.sleep(1)
            print(" Robot odpowiada")
        except Exception as e:
            print(f" Problem z połączeniem: {e}")
            print("   Kontynuujemy test...")
        
        for pos_idx, target_pos in enumerate(target_positions_mm):
            print(f"\n--- Pozycja {pos_idx+1}/{len(target_positions_mm)}: {target_pos} mm ---")
            
            position_measurements = []
            
            for cycle in range(num_cycles):
                print(f"  Cykl {cycle+1}/{num_cycles}... ", end='', flush=True)
                
                try:
                    if cycle > 0:
                        print("HOME ", end='', flush=True)
                        self.command_queue.put("command:0,0,0,0,0,0")
                        time.sleep(settle_time + 2)  # +2s dla lepszej stabilności
                    
                    if self.adapter and self.adapter.is_calibrated:
                        old_pos_m = self.adapter.transform_new_to_old(np.array(target_pos) / 1000.0)
                        old_pos_mm = old_pos_m * 1000.0
                        motor_commands = self.predictor.predict(old_pos_mm)
                    else:
                        motor_commands = self.predictor.predict(target_pos)
                    
                    motor_commands_int = np.rint(motor_commands).astype(int)
                    command_payload = ",".join(map(str, motor_commands_int))
                    
                    print("MOVE ", end='', flush=True)
                    self.command_queue.put(f"command:{command_payload}")
                    
                    time.sleep(settle_time + 3) 
                    
                    measurement = None
                    for attempt in range(2):
                        try:
                            print(f"MEASURE ", end='', flush=True)
                            measurement = self.measure_position_with_mode(
                                measurement_time=3.0,  
                                show_preview=show_preview
                            )
                            if measurement:
                                break
                            else:
                                print("RETRY ", end='', flush=True)
                                time.sleep(1)
                        except Exception as e:
                            print(f"[Błąd pomiaru: {e}] ", end='', flush=True)
                            time.sleep(2)
                    
                    if measurement:
                        actual_pos = measurement['position_mm']
                        position_measurements.append(actual_pos)
                        error = np.linalg.norm(actual_pos - target_pos)
                        print(f" Błąd: {error:.2f}mm")
                    else:
                        print(" BŁĄD POMIARU!")
                        results['failed_measurements'] += 1
                    
                    if cycle < num_cycles - 1:
                        time.sleep(2) 
                        
                except Exception as e:
                    print(f" Błąd cyklu: {e}")
                    results['failed_measurements'] += 1
                    time.sleep(5)  
            
            if len(position_measurements) > 0:
                measurements_array = np.array(position_measurements)
                mean_pos = np.mean(measurements_array, axis=0)
                std_pos = np.std(measurements_array, axis=0)
                max_std = np.max(std_pos)
                
                range_pos = np.max(measurements_array, axis=0) - np.min(measurements_array, axis=0)
                max_range = np.max(range_pos)
                
                mean_error = np.linalg.norm(mean_pos - target_pos)
                
                results['positions'].append(target_pos)
                results['measurements'].append(measurements_array)
                results['errors'].append([np.linalg.norm(m - target_pos) for m in position_measurements])
                
                print(f"\n  WYNIKI dla pozycji {target_pos}:")
                print(f"    Pomiarów udanych: {len(position_measurements)}/{num_cycles}")
                print(f"    Średnia pozycja: [{mean_pos[0]:.2f}, {mean_pos[1]:.2f}, {mean_pos[2]:.2f}] mm")
                print(f"    Odchylenie std:  [{std_pos[0]:.2f}, {std_pos[1]:.2f}, {std_pos[2]:.2f}] mm")
                print(f"    Rozrzut:         [{range_pos[0]:.2f}, {range_pos[1]:.2f}, {range_pos[2]:.2f}] mm")
                print(f"    Max odchylenie:  {max_std:.2f} mm")
                print(f"    Max rozrzut:     {max_range:.2f} mm")
                print(f"    Błąd średni:     {mean_error:.2f} mm")
            else:
                print(f"   BRAK POMIARÓW dla pozycji {target_pos}")
        
        total_expected = len(target_positions_mm) * num_cycles
        success_rate = ((total_expected - results['failed_measurements']) / total_expected) * 100
        
        print(f"\n STATYSTYKI TESTÓW:")
        print(f"    Pomiarów udanych: {total_expected - results['failed_measurements']}/{total_expected} ({success_rate:.1f}%)")
        print(f"    Pomiarów nieudanych: {results['failed_measurements']}")
        
        if success_rate < 80:
            print("\n OSTRZEŻENIE: Niska skuteczność pomiarów!")
            print("   Możliwe przyczyny:")
            print("   - Niestabilne połączenie WiFi")
            print("   - Problemy z zasilaniem robota")
            print("   - Słaba widoczność markerów")
            print("   - Interferencia WiFi")
        elif success_rate < 95:
            print("\n Skuteczność można poprawić")
        else:
            print("\n Doskonała skuteczność pomiarów!")
        
        if results['measurements']:
            all_stds = []
            all_ranges = []
            all_errors = []
            
            for measurements in results['measurements']:
                all_stds.append(np.max(np.std(measurements, axis=0)))
                all_ranges.append(np.max(np.max(measurements, axis=0) - np.min(measurements, axis=0)))
            
            for errors in results['errors']:
                all_errors.extend(errors)
            
            results['stats'] = {
                'mean_std': np.mean(all_stds),
                'max_std': np.max(all_stds),
                'mean_range': np.mean(all_ranges),
                'max_range': np.max(all_ranges),
                'mean_error': np.mean(all_errors),
                'max_error': np.max(all_errors),
                'success_rate': success_rate,
                'measurement_mode': 'single_marker' if self.use_single_marker else 'full_board'
            }
            
            print("\n" + "="*60)
            print(" PODSUMOWANIE TESTU POWTARZALNOŚCI")
            print("="*60)
            print(f"  Średnie odchylenie std:  {results['stats']['mean_std']:.2f} mm")
            print(f"  Max odchylenie std:      {results['stats']['max_std']:.2f} mm")
            print(f"  Średni rozrzut:          {results['stats']['mean_range']:.2f} mm")
            print(f"  Max rozrzut:             {results['stats']['max_range']:.2f} mm")
            print(f"  Średni błąd pozycji:     {results['stats']['mean_error']:.2f} mm")
            print(f"  Max błąd pozycji:        {results['stats']['max_error']:.2f} mm")
            print(f"  Skuteczność pomiarów:    {success_rate:.1f}%")
            
            if results['stats']['mean_std'] < 1.0:
                print("   DOSKONAŁA powtarzalność (<1mm)")
            elif results['stats']['mean_std'] < 2.0:
                print("   DOBRA powtarzalność (1-2mm)")
            elif results['stats']['mean_std'] < 5.0:
                print("   ŚREDNIA powtarzalność (2-5mm)")
            else:
                print("   SŁABA powtarzalność (>5mm)")
        
        self.test_results['repeatability'] = results
        return results

    

    def test_hysteresis(self, test_positions_mm, approach_distance=30, settle_time=3.0):
        """
        Test histerezy - różnice w osiąganiu pozycji z różnych kierunków
        
        Args:
            test_positions_mm: lista pozycji do testu
            approach_distance: odległość podejścia [mm]
            settle_time: czas stabilizacji [s]
        """
        print("\n" + "="*60)
        print(" TEST HISTEREZY")
        print("="*60)
        
        results = {
            'positions': [],
            'approach_from_above': [],
            'approach_from_below': [],
            'hysteresis_errors': []
        }
        
        for target_pos in test_positions_mm:
            print(f"\nTestowanie pozycji: {target_pos} mm")
            
            approach_pos_above = target_pos.copy()
            approach_pos_above[2] += approach_distance
            
            motor_commands = self.predictor.predict(approach_pos_above)
            motor_commands_int = np.rint(motor_commands).astype(int)
            self.command_queue.put(f"command:{','.join(map(str, motor_commands_int))}")
            time.sleep(settle_time)
            
            motor_commands = self.predictor.predict(target_pos)
            motor_commands_int = np.rint(motor_commands).astype(int)
            self.command_queue.put(f"command:{','.join(map(str, motor_commands_int))}")
            time.sleep(settle_time)
            
            measurement_above = self.measure_position_with_mode(measurement_time=2.0)
            
            approach_pos_below = target_pos.copy()
            approach_pos_below[2] -= approach_distance
            
            motor_commands = self.predictor.predict(approach_pos_below)
            motor_commands_int = np.rint(motor_commands).astype(int)
            self.command_queue.put(f"command:{','.join(map(str, motor_commands_int))}")
            time.sleep(settle_time)
            
            motor_commands = self.predictor.predict(target_pos)
            motor_commands_int = np.rint(motor_commands).astype(int)
            self.command_queue.put(f"command:{','.join(map(str, motor_commands_int))}")
            time.sleep(settle_time)
            
            measurement_below = self.measure_position_with_mode(measurement_time=2.0)
            
            if measurement_above and measurement_below:
                pos_above = measurement_above['position_mm']
                pos_below = measurement_below['position_mm']
                hysteresis = np.linalg.norm(pos_above - pos_below)
                
                results['positions'].append(target_pos)
                results['approach_from_above'].append(pos_above)
                results['approach_from_below'].append(pos_below)
                results['hysteresis_errors'].append(hysteresis)
                
                print(f"  Z góry:  [{pos_above[0]:.1f}, {pos_above[1]:.1f}, {pos_above[2]:.1f}] mm")
                print(f"  Z dołu:  [{pos_below[0]:.1f}, {pos_below[1]:.1f}, {pos_below[2]:.1f}] mm")
                print(f"  Histereza: {hysteresis:.2f} mm")
        
        if results['hysteresis_errors']:
            mean_hysteresis = np.mean(results['hysteresis_errors'])
            max_hysteresis = np.max(results['hysteresis_errors'])
            
            print("\n" + "="*60)
            print(" PODSUMOWANIE HISTEREZY")
            print("="*60)
            print(f"  Średnia histereza: {mean_hysteresis:.2f} mm")
            print(f"  Max histereza:     {max_hysteresis:.2f} mm")
            
            if mean_hysteresis < 1.0:
                print("   Minimalna histereza")
            elif mean_hysteresis < 3.0:
                print("   Umiarkowana histereza")
            else:
                print("   Znacząca histereza")
        
        self.test_results['hysteresis'] = results
        return results
    
    def test_position_drift(self, test_position_mm, duration_minutes=10, sample_interval=30):
        """
        Test dryfu pozycji
        Mierzy zarówno dryf mechaniczny (od punktu startowego),
        jak i całkowity błąd utrzymania pozycji (od celu).
        """
        print("\n" + "="*60)
        print("TEST DRYFU POZYCJI")
        print("="*60)
        print(f"Pozycja docelowa: {test_position_mm} mm")
        print(f"Czas testu: {duration_minutes} minut")
        print(f"Interwał próbkowania: {sample_interval} sekund")

        motor_commands = self.predictor.predict(test_position_mm)
        motor_commands_int = np.rint(motor_commands).astype(int)
        self.command_queue.put(f"command:{','.join(map(str, motor_commands_int))}")
        time.sleep(5)

        results = {
            'timestamps': [],
            'positions': [],
            'mechanical_drift': [], # Dryf od pozycji startowej
            'target_error': []      # Błąd względem celu
        }

        start_time = time.time()
        duration_seconds = duration_minutes * 60

        # Pierwszy pomiar referencyjny
        initial_measurement = self.measure_position_with_mode(measurement_time=3.0) 
        if not initial_measurement:
            print(" Błąd początkowego pomiaru! Nie można rozpocząć testu.")
            return None

        reference_pos = initial_measurement['position_mm']
        target_pos_array = np.array(test_position_mm)
        initial_error = np.linalg.norm(reference_pos - target_pos_array)
        sample_count = 0

        print(f"\nPozycja docelowa:      [{target_pos_array[0]:.1f}, {target_pos_array[1]:.1f}, {target_pos_array[2]:.1f}] mm")
        print(f"Pozycja referencyjna:  [{reference_pos[0]:.1f}, {reference_pos[1]:.1f}, {reference_pos[2]:.1f}] mm")
        print(f"Błąd początkowy:       {initial_error:.2f} mm")
        print("\nRozpoczynam monitorowanie dryfu...")

        while (time.time() - start_time) < duration_seconds:
            elapsed = time.time() - start_time

            measurement = self.measure_position_with_mode(measurement_time=1.5)

            if measurement:
                current_pos = measurement['position_mm']
                mech_drift = np.linalg.norm(current_pos - reference_pos)
                total_error = np.linalg.norm(current_pos - target_pos_array)

                results['timestamps'].append(elapsed)
                results['positions'].append(current_pos)
                results['mechanical_drift'].append(mech_drift)
                results['target_error'].append(total_error)

                sample_count += 1
                print(f"  [{sample_count:3d}] t={elapsed/60:.1f}min: "
                      f"Dryf mech.={mech_drift:.2f}mm, "
                      f"Błąd całkowity={total_error:.2f}mm")

            sleep_duration = max(0, sample_interval - (time.time() - (start_time + elapsed)))
            time.sleep(sleep_duration)

        if results['mechanical_drift']:
            max_mech_drift = np.max(results['mechanical_drift'])
            final_total_error = results['target_error'][-1]
            max_total_error = np.max(results['target_error'])

            print("\n" + "="*60)
            print(" PODSUMOWANIE DRYFU")
            print("="*60)
            print(f"  Błąd początkowy (niedokładność IK): {initial_error:.2f} mm")
            print(f"  Maksymalny dryf mechaniczny:        {max_mech_drift:.2f} mm")
            print(f"  Maksymalny całkowity błąd pozycji:  {max_total_error:.2f} mm")
            print(f"  Końcowy całkowity błąd pozycji:     {final_total_error:.2f} mm")

            if max_mech_drift < 1.0:
                print("   Doskonała stabilność mechaniczna (<1mm dryfu)")
            elif max_mech_drift < 3.0:
                print("   Niewielki dryf mechaniczny (1-3mm)")
            else:
                print("   Znaczący dryf mechaniczny (>3mm) - sprawdź luzy, temperaturę silników.")

            results['stats'] = {
                'initial_error': initial_error,
                'max_mechanical_drift': max_mech_drift,
                'max_target_error': max_total_error,
                'final_target_error': final_total_error
            }

        self.test_results['drift'] = results
        return results
    

    def test_workspace_boundaries(self, grid_points=5, z_levels=3):
        """
        Test granic przestrzeni roboczej
        
        Args:
            grid_points: liczba punktów w siatce XY
            z_levels: liczba poziomów Z
        """
        print("\n" + "="*60)
        print(" TEST PRZESTRZENI ROBOCZEJ")
        print("="*60)
        
        x_range = np.linspace(-150, 150, grid_points)
        y_range = np.linspace(-150, 150, grid_points)
        z_range = np.linspace(-200, -50, z_levels)
        
        results = {
            'tested_points': [],
            'reachable_points': [],
            'unreachable_points': [],
            'actual_positions': [],
            'position_errors': []
        }
        
        total_points = len(x_range) * len(y_range) * len(z_range)
        point_count = 0
        
        print(f"Testowanie {total_points} punktów...")
        
        for z in z_range:
            for y in y_range:
                for x in x_range:
                    point_count += 1
                    target_pos = [x, y, z]
                    
                    print(f"  [{point_count}/{total_points}] Punkt: {target_pos} mm...", end='')
                    
                    try:
                        motor_commands = self.predictor.predict(target_pos)
                        
                        if np.all(motor_commands >= self.predictor.config['motor_limits'][0]) and \
                           np.all(motor_commands <= self.predictor.config['motor_limits'][1]):
                            
                            motor_commands_int = np.rint(motor_commands).astype(int)
                            self.command_queue.put(f"command:{','.join(map(str, motor_commands_int))}")
                            time.sleep(2)
                            
                            measurement = self.measure_position_with_mode(measurement_time=1.0)
                            
                            if measurement:
                                actual_pos = measurement['position_mm']
                                error = np.linalg.norm(actual_pos - target_pos)
                                
                                results['reachable_points'].append(target_pos)
                                results['actual_positions'].append(actual_pos)
                                results['position_errors'].append(error)
                                
                                print(f"  Osiągalny (błąd: {error:.1f}mm)")
                            else:
                                results['unreachable_points'].append(target_pos)
                                print(f"  Błąd pomiaru")
                        else:
                            results['unreachable_points'].append(target_pos)
                            print(f"  Poza limitami silników")
                            
                    except Exception as e:
                        results['unreachable_points'].append(target_pos)
                        print(f"  Błąd: {e}")
                    
                    results['tested_points'].append(target_pos)
        
        reachability = len(results['reachable_points']) / len(results['tested_points']) * 100
        
        print("\n" + "="*60)
        print(" PODSUMOWANIE PRZESTRZENI ROBOCZEJ")
        print("="*60)
        print(f"  Przetestowanych punktów: {len(results['tested_points'])}")
        print(f"  Osiągalnych: {len(results['reachable_points'])} ({reachability:.1f}%)")
        print(f"  Nieosiągalnych: {len(results['unreachable_points'])}")
        
        if results['position_errors']:
            mean_error = np.mean(results['position_errors'])
            max_error = np.max(results['position_errors'])
            print(f"  Średni błąd pozycji: {mean_error:.2f} mm")
            print(f"  Max błąd pozycji: {max_error:.2f} mm")
        
        self.test_results['workspace'] = results
        return results
    

    def test_measurement_modes_comparison(self, test_positions_mm, num_samples=20):
        """
        Porównaj dokładność pomiaru między pełną tablicą a pojedynczym markerem
        
        Args:
            test_positions_mm: lista pozycji do testu
            num_samples: liczba próbek na pozycję
        """
        print("\n" + "="*60)
        print(" TEST PORÓWNANIA TRYBÓW POMIARU")
        print("="*60)
        
        results = {
            'full_board': {'positions': [], 'stds': []},
            'single_marker': {'positions': [], 'stds': []},
            'differences': []
        }
        
        for target_pos in test_positions_mm:
            print(f"\nPozycja testowa: {target_pos} mm")
            
            motor_commands = self.predictor.predict(target_pos)
            motor_commands_int = np.rint(motor_commands).astype(int)
            self.command_queue.put(f"command:{','.join(map(str, motor_commands_int))}")
            time.sleep(3)
            
            self.set_reference_mode(use_single_marker=False)
            measurements_full = []
            
            print("  Pomiar z pełną tablicą ChArUco...")
            for _ in range(num_samples):
                measurement = self.measure_position_with_mode(measurement_time=0.5)
                if measurement:
                    measurements_full.append(measurement['position_mm'])
            
            if measurements_full:
                mean_full = np.mean(measurements_full, axis=0)
                std_full = np.std(measurements_full, axis=0)
                results['full_board']['positions'].append(mean_full)
                results['full_board']['stds'].append(std_full)
                print(f"    Średnia: [{mean_full[0]:.2f}, {mean_full[1]:.2f}, {mean_full[2]:.2f}] mm")
                print(f"    Std:     [{std_full[0]:.2f}, {std_full[1]:.2f}, {std_full[2]:.2f}] mm")
            
            # Test z pojedynczym markerem
            self.set_reference_mode(use_single_marker=True, marker_id=0)
            measurements_single = []
            
            print("  Pomiar z pojedynczym markerem...")
            for _ in range(num_samples):
                measurement = self.measure_position_with_mode(measurement_time=0.5)
                if measurement:
                    measurements_single.append(measurement['position_mm'])
            
            if measurements_single:
                mean_single = np.mean(measurements_single, axis=0)
                std_single = np.std(measurements_single, axis=0)
                results['single_marker']['positions'].append(mean_single)
                results['single_marker']['stds'].append(std_single)
                print(f"    Średnia: [{mean_single[0]:.2f}, {mean_single[1]:.2f}, {mean_single[2]:.2f}] mm")
                print(f"    Std:     [{std_single[0]:.2f}, {std_single[1]:.2f}, {std_single[2]:.2f}] mm")
            
            if measurements_full and measurements_single:
                diff = np.linalg.norm(mean_full - mean_single)
                results['differences'].append(diff)
                print(f"  Różnica między trybami: {diff:.2f} mm")
        
        if results['differences']:
            print("\n" + "="*60)
            print(" PODSUMOWANIE PORÓWNANIA")
            print("="*60)
            
            mean_diff = np.mean(results['differences'])
            max_diff = np.max(results['differences'])
            
            if results['full_board']['stds']:
                mean_std_full = np.mean([np.max(s) for s in results['full_board']['stds']])
                print(f"  Pełna tablica - średnie std: {mean_std_full:.2f} mm")
            
            if results['single_marker']['stds']:
                mean_std_single = np.mean([np.max(s) for s in results['single_marker']['stds']])
                print(f"  Pojedynczy marker - średnie std: {mean_std_single:.2f} mm")
            
            print(f"  Średnia różnica między trybami: {mean_diff:.2f} mm")
            print(f"  Max różnica między trybami: {max_diff:.2f} mm")
            
            if results['full_board']['stds'] and results['single_marker']['stds']:
                if mean_std_full < mean_std_single:
                    print("   Pełna tablica jest dokładniejsza")
                else:
                    print("   Pojedynczy marker może być wystarczający")
        
        self.test_results['mode_comparison'] = results
        return results
    

    def generate_report(self, filename=None):
        """
        Generuj raport PDF z wynikami testów
        """
        if not self.test_results:
            print(" Brak wyników testów do raportowania!")
            return
        
        if filename is None:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            filename = f"robot_test_report_{timestamp}.pdf"
        
        with PdfPages(filename) as pdf:
            fig = plt.figure(figsize=(8.5, 11))
            fig.text(0.5, 0.7, 'RAPORT TESTÓW ROBOTA CONTINUUM', 
                    ha='center', size=20, weight='bold')
            fig.text(0.5, 0.6, datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                    ha='center', size=12)
            
            test_list = "\n".join([f"• {test}" for test in self.test_results.keys()])
            fig.text(0.5, 0.4, f"Wykonane testy:\n{test_list}",
                    ha='center', size=10)
            
            pdf.savefig(fig)
            plt.close()
            
            if 'repeatability' in self.test_results:
                fig, axes = plt.subplots(2, 2, figsize=(11, 8.5))
                fig.suptitle('Test Powtarzalności', fontsize=16)
                
                data = self.test_results['repeatability']
                
                if data['errors']:
                    all_errors = [e for errors in data['errors'] for e in errors]
                    axes[0, 0].hist(all_errors, bins=20, edgecolor='black')
                    axes[0, 0].set_xlabel('Błąd pozycji [mm]')
                    axes[0, 0].set_ylabel('Liczba pomiarów')
                    axes[0, 0].set_title('Rozkład błędów pozycjonowania')
                    
                    axes[0, 1].boxplot(data['errors'])
                    axes[0, 1].set_xlabel('Pozycja testowa')
                    axes[0, 1].set_ylabel('Błąd [mm]')
                    axes[0, 1].set_title('Błędy dla różnych pozycji')
                    
                    if data['measurements']:
                        for i, measurements in enumerate(data['measurements']):
                            axes[1, 0].scatter(measurements[:, 0], measurements[:, 1],
                                             label=f'Poz {i+1}', alpha=0.6)
                        axes[1, 0].set_xlabel('X [mm]')
                        axes[1, 0].set_ylabel('Y [mm]')
                        axes[1, 0].set_title('Rozrzut pozycji XY')
                        axes[1, 0].legend()
                        
                        for i, (measurements, errors) in enumerate(zip(data['measurements'], data['errors'])):
                            axes[1, 1].scatter(measurements[:, 2], errors,
                                             label=f'Poz {i+1}', alpha=0.6)
                        axes[1, 1].set_xlabel('Z [mm]')
                        axes[1, 1].set_ylabel('Błąd [mm]')
                        axes[1, 1].set_title('Błąd vs wysokość Z')
                
                plt.tight_layout()
                pdf.savefig(fig)
                plt.close()
            
            if 'drift' in self.test_results:
                fig, axes = plt.subplots(2, 1, figsize=(11, 8.5))
                fig.suptitle('Test Dryfu Pozycji', fontsize=16)
                
                data = self.test_results['drift']
                
                if data['timestamps']:
                    time_min = np.array(data['timestamps']) / 60
                    
                    axes[0].plot(time_min, data['deviations'], 'b-', linewidth=2)
                    axes[0].set_xlabel('Czas [min]')
                    axes[0].set_ylabel('Dryf [mm]')
                    axes[0].set_title('Dryf pozycji w czasie')
                    axes[0].grid(True, alpha=0.3)
                    
                    positions = np.array(data['positions'])
                    axes[1].plot(time_min, positions[:, 0], 'r-', label='X', alpha=0.7)
                    axes[1].plot(time_min, positions[:, 1], 'g-', label='Y', alpha=0.7)
                    axes[1].plot(time_min, positions[:, 2], 'b-', label='Z', alpha=0.7)
                    axes[1].set_xlabel('Czas [min]')
                    axes[1].set_ylabel('Pozycja [mm]')
                    axes[1].set_title('Zmiana pozycji w czasie')
                    axes[1].legend()
                    axes[1].grid(True, alpha=0.3)
                
                plt.tight_layout()
                pdf.savefig(fig)
                plt.close()
        
        print(f" Raport zapisany jako: {filename}")
        return filename