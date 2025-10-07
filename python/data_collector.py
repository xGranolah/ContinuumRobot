# continuum_data_collector.py - Naprawiona wersja dla Windows
import cv2
import cv2.aruco as aruco
import numpy as np
import time
import csv
import random
import json
import threading
import websocket
from datetime import datetime
from scipy.spatial.transform import Rotation as R
import logging
import sys
import os


class Config:
    ROBOT_IP = "192.168.1.168"  # Zmień na IP twojego ESP32
    ROBOT_WS_URL = f"ws://{ROBOT_IP}/ws"
    
    # Kamera (DroidCam)
    CAMERA_URL = 0  # URL DroidCam lub 0 dla USB
    CAMERA_WIDTH = 1920
    CAMERA_HEIGHT = 1080
    
    # Kalibracja kamery (jeśli masz - jeśli nie, ustaw None)
    CAMERA_MATRIX_FILE = "droidcam_camera_matrix_1920x1080.npy"
    DIST_COEFFS_FILE = "droidcam_dist_coeffs_1920x1080.npy"
    
    # ArUco markery
    BASE_MARKER_ID = 17        # Marker na podstawie robota
    EFFECTOR_MARKER_ID = 0     # Marker na effektorze
    MARKER_SIZE = 0.020        # Rozmiar markera w metrach
    ARUCO_DICT = aruco.DICT_6X6_250
    
    # Parametry robota
    MAX_STEPS = -160           # Maksymalne naciągnięcie linki
    LARGE_WHEEL_DIAMETER = 60.0  # mm - silniki 1,3,5
    SMALL_WHEEL_DIAMETER = 40.0  # mm - silniki 2,4,6
    GEAR_RATIO = LARGE_WHEEL_DIAMETER / SMALL_WHEEL_DIAMETER
    
    # Zbieranie danych
    DATA_FILE = "robot_training_data.csv"
    SETTLE_TIME = 1.0          # Czas oczekiwania po ruchu
    MOVE_TIMEOUT = 20.0        # Timeout
    SAMPLES_PER_BATCH = 50     # Ile próbek w batch'u
    

    LOG_LEVEL = logging.INFO


if sys.platform == "win32":
    sys.stdout.reconfigure(encoding='utf-8')

logging.basicConfig(
    level=Config.LOG_LEVEL,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('data_collector.log', encoding='utf-8'),
        logging.StreamHandler(sys.stdout)
    ]
)
logger = logging.getLogger(__name__)


class RobotController:
    def __init__(self, ws_url):
        self.ws_url = ws_url
        self.ws = None
        self.connected = False
        self.move_complete = threading.Event()
        self.current_position = [0, 0, 0, 0, 0, 0]
        self.connection_lock = threading.Lock()
        self.debug_mode = True
        
    def connect(self, max_retries=3):
        """Połącz z robotem z retry logic"""
        for attempt in range(max_retries):
            try:
                logger.info(f"Proba polaczenia z robotem {attempt + 1}/{max_retries}")
                logger.info(f"URL: {self.ws_url}")
                
                self.ws = websocket.WebSocket()
                self.ws.settimeout(15.0)  
                self.ws.connect(self.ws_url)
                
                self.connected = True
                logger.info("SUKCES: Polaczono z robotem")
                
                test_msg = json.dumps({"command": "get_position"})
                logger.info(f"Wysylam test: {test_msg}")
                self.ws.send(test_msg)
                
                try:
                    response = self.ws.recv()
                    logger.info(f"Odpowiedz robota: {response}")
                except Exception as e:
                    logger.warning(f"Brak odpowiedzi na test: {e}")
                
                return True
                
            except Exception as e:
                logger.error(f"BLAD polaczenia: {e}")
                if self.ws:
                    try:
                        self.ws.close()
                    except:
                        pass
                self.ws = None
                self.connected = False
                
                if attempt < max_retries - 1:
                    logger.info("Czekam 3s przed kolejna proba...")
                    time.sleep(3.0)
                    
        return False
    
    def disconnect(self):
        """Rozłącz z robotem"""
        with self.connection_lock:
            if self.ws:
                try:
                    self.ws.close()
                except:
                    pass
                self.ws = None
            self.connected = False
            logger.info("Rozlaczono z robotem")
            
    def _send_command(self, command_data):
        """Wysyłanie komendy do robota"""
        if not self.connected or not self.ws:
            raise Exception("Robot nie jest polaczony")
            
        try:
            if isinstance(command_data, str):
                message = command_data
            else:
                message = json.dumps(command_data)
                
            if self.debug_mode:
                logger.info(f"Wysylam komende: {message}")
                
            self.ws.send(message)
            return True
            
        except Exception as e:
            logger.error(f"Blad wysylania komendy: {e}")
            self.connected = False
            return False
    
    def move_to_position(self, positions, timeout=None):
        """Przejedź do zadanej pozycji i czekaj na zakończenie"""
        if timeout is None:
            timeout = Config.MOVE_TIMEOUT
            
        # Walidacja pozycji
        for i, pos in enumerate(positions):
            if pos < Config.MAX_STEPS or pos > 0:
                raise ValueError(f"Pozycja silnika {i+1} poza zakresem: {pos}")
        
        logger.info(f"RUCH DO: {positions}")
        
        self.move_complete.clear()
        
        command = {
            "command": "move",
            "positions": positions
        }
        
        if not self._send_command(command):
            raise Exception("Nie udalo sie wyslac komendy ruchu")
        
        logger.info(f"Czekam na zakonczenie ruchu (timeout: {timeout}s)...")
        
        if self.move_complete.wait(timeout):
            logger.info("SUKCES: Ruch zakonczony")
            self.current_position = positions.copy()
            return True
        else:
            logger.error("TIMEOUT: Ruch nie zakonczyl sie w czasie")
            return False
    
    def home(self):
        """Powrót do pozycji zerowej"""
        logger.info("Powrot do pozycji zerowej...")
        return self.move_to_position([0, 0, 0, 0, 0, 0])
    
    def listen_for_responses(self):
        """Słuchaj odpowiedzi z robota"""
        logger.info("Rozpoczynam sluchanie odpowiedzi z robota...")
        
        while self.connected:
            try:
                if not self.ws:
                    break
                    
                self.ws.settimeout(2.0)  
                message = self.ws.recv()
                
                if self.debug_mode:
                    logger.info(f"Otrzymano z robota: {message}")
                
                try:
                    data = json.loads(message)
                    if data.get("status") == "move_complete":
                        logger.info("Otrzymano sygnał: move_complete")
                        self.move_complete.set()
                        if "positions" in data:
                            self.current_position = data["positions"]
                except json.JSONDecodeError:
                    if "move_complete" in message:
                        logger.info("Otrzymano tekst: move_complete")
                        self.move_complete.set()
                        
            except websocket._exceptions.WebSocketTimeoutException:
                continue  
            except Exception as e:
                if self.connected:  
                    logger.error(f"Blad odbioru wiadomosci: {e}")
                break
                
        logger.info("Zakonczono sluchanie odpowiedzi z robota")


class VisionSystem:
    def __init__(self):
        self.cap = None
        self.camera_matrix = None
        self.dist_coeffs = None
        self.detector = None
        self.frame_counter = 0
        
    def initialize_camera(self):
        """Inicjalizacja kamery"""
        logger.info("Inicjalizacja kamery...")
        
        camera_sources = [Config.CAMERA_URL, 0, 1]
        
        for source in camera_sources:
            try:
                logger.info(f"Probuje zrodlo kamery: {source}")
                
                if isinstance(source, str) and source.startswith('http'):
                    self.cap = cv2.VideoCapture(source)
                else:
                    self.cap = cv2.VideoCapture(source, cv2.CAP_DSHOW)  
                
                if self.cap.isOpened():
                    self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, Config.CAMERA_WIDTH)
                    self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, Config.CAMERA_HEIGHT)
                    
                    ret, frame = self.cap.read()
                    if ret and frame is not None:
                        logger.info(f"SUKCES: Kamera dziala, rozmiar: {frame.shape}")
                        return True
                        
                if self.cap:
                    self.cap.release()
                    self.cap = None
                
            except Exception as e:
                logger.error(f"BLAD kamery {source}: {e}")
                if self.cap:
                    self.cap.release()
                    self.cap = None
        
        raise Exception("Nie udalo sie zainicjalizowac zadnej kamery")
    
    def load_calibration(self):
        """Załaduj kalibrację kamery"""
        try:
            if Config.CAMERA_MATRIX_FILE and Config.DIST_COEFFS_FILE:
                if os.path.exists(Config.CAMERA_MATRIX_FILE) and os.path.exists(Config.DIST_COEFFS_FILE):
                    self.camera_matrix = np.load(Config.CAMERA_MATRIX_FILE)
                    self.dist_coeffs = np.load(Config.DIST_COEFFS_FILE)
                    logger.info("Zaladowano kalibracje kamery")
                else:
                    logger.warning("Pliki kalibracji nie istnieja")
                    self._use_default_calibration()
            else:
                logger.info("Brak sciezek do kalibracji - uzywam domyslnych wartosci")
                self._use_default_calibration()
                
        except Exception as e:
            logger.error(f"Blad ladowania kalibracji: {e}")
            self._use_default_calibration()
    
    def _use_default_calibration(self):
        """Użyj przybliżonych wartości kalibracji"""
        logger.info("Uzywam przyblizonych wartosci kalibracji")
        self.camera_matrix = np.array([
            [800, 0, Config.CAMERA_WIDTH/2],
            [0, 800, Config.CAMERA_HEIGHT/2],
            [0, 0, 1]
        ], dtype=np.float32)
        self.dist_coeffs = np.zeros((4, 1))
    
    def initialize_aruco(self):
        """Inicjalizacja detektora ArUco"""
        dictionary = aruco.getPredefinedDictionary(Config.ARUCO_DICT)
        parameters = aruco.DetectorParameters()
        self.detector = aruco.ArucoDetector(dictionary, parameters)
        logger.info("Detektor ArUco zainicjalizowany")
    
    def detect_markers(self, frame):
        """Wykryj markery i zwróć ich pozy"""
        self.frame_counter += 1
        
        corners, ids, _ = self.detector.detectMarkers(frame)
        
        poses = {}
        
        if ids is not None:
            aruco.drawDetectedMarkers(frame, corners, ids)
            
            if self.frame_counter % 30 == 0:  
                logger.info(f"Wykryto markery: {ids.flatten().tolist()}")
            
            for i, marker_id in enumerate(ids.flatten()):
                if marker_id in [Config.BASE_MARKER_ID, Config.EFFECTOR_MARKER_ID]:
                    try:
                        rvecs, tvecs, _ = aruco.estimatePoseSingleMarkers(
                            corners[i], Config.MARKER_SIZE, 
                            self.camera_matrix, self.dist_coeffs
                        )
                        
                        if rvecs is not None and tvecs is not None:
                            rvec = rvecs[0][0]
                            tvec = tvecs[0][0]
                            
                            rotation_matrix, _ = cv2.Rodrigues(rvec)
                            transform_matrix = np.eye(4)
                            transform_matrix[:3, :3] = rotation_matrix
                            transform_matrix[:3, 3] = tvec
                            
                            poses[marker_id] = {
                                'transform': transform_matrix,
                                'rvec': rvec,
                                'tvec': tvec
                            }
                            
                            cv2.drawFrameAxes(frame, self.camera_matrix, self.dist_coeffs,
                                            rvec, tvec, Config.MARKER_SIZE * 0.5)
                                            
                    except Exception as e:
                        logger.warning(f"Blad estymacji pozy markera {marker_id}: {e}")
        else:
            if self.frame_counter % 60 == 0:  
                logger.warning("Nie wykryto zadnych markerow")
        
        return poses, frame
    
    def calculate_relative_pose(self, poses):
        """Oblicz względną pozę efektora względem bazy"""
        if Config.BASE_MARKER_ID not in poses or Config.EFFECTOR_MARKER_ID not in poses:
            return None
            
        try:
            base_transform = poses[Config.BASE_MARKER_ID]['transform']
            effector_transform = poses[Config.EFFECTOR_MARKER_ID]['transform']
            
            # Względna transformacja: T_rel = T_base^-1 * T_effector
            relative_transform = np.linalg.inv(base_transform) @ effector_transform
            
            position = relative_transform[:3, 3] * 1000  
            rotation_matrix = relative_transform[:3, :3]
            
            # Konwertuj rotację na kwaternion
            rotation = R.from_matrix(rotation_matrix)
            quaternion = rotation.as_quat()  # [x, y, z, w]
            
            return {
                'position': position,      # [x, y, z] w mm
                'quaternion': quaternion,  # [x, y, z, w]
                'transform': relative_transform
            }
            
        except Exception as e:
            logger.error(f"Blad obliczania wzglednej pozy: {e}")
            return None
    
    def read_frame(self):
        """Przeczytaj klatkę z kamery"""
        if not self.cap or not self.cap.isOpened():
            return None
            
        ret, frame = self.cap.read()
        return frame if ret else None
    
    def release(self):
        """Zwolnij zasoby kamery"""
        if self.cap:
            self.cap.release()


class DataCollector:
    def __init__(self):
        self.robot = RobotController(Config.ROBOT_WS_URL)
        self.vision = VisionSystem()
        self.data_buffer = []
        self.running = False
        
    def initialize(self):
        """Inicjalizacja wszystkich systemów"""
        logger.info("Inicjalizacja systemu zbierania danych...")
        
        if not self.robot.connect():
            raise Exception("Nie udalo sie polaczyc z robotem")
        
        response_thread = threading.Thread(
            target=self.robot.listen_for_responses, 
            daemon=True
        )
        response_thread.start()
        
        self.vision.initialize_camera()
        self.vision.load_calibration()
        self.vision.initialize_aruco()
        
        # Test kamery - pokaż live obraz przez 5 sekund
        logger.info("Test kamery - pokazuje live obraz przez 5 sekund...")
        self.test_camera_feed()
        
        # Powrót do pozycji zerowej
        logger.info("Powrot do pozycji zerowej...")
        if not self.robot.home():
            logger.warning("Nie udalo sie wrocic do pozycji zerowej")
        
        time.sleep(2.0)  # Stabilizacja
        
        logger.info("System zainicjalizowany")
    
    def test_camera_feed(self):
        """Test podglądu kamery"""
        logger.info("Test podgladu kamery - nacisnij 'q' aby zakonczyc")
        
        start_time = time.time()
        while time.time() - start_time < 5.0:
            frame = self.vision.read_frame()
            if frame is None:
                logger.error("Nie mozna odczytac klatki z kamery")
                break
            
            poses, annotated_frame = self.vision.detect_markers(frame)
            
            relative_pose = self.vision.calculate_relative_pose(poses)
            
            info_text = f"Markery: {len(poses)}"
            if relative_pose is not None:
                pos = relative_pose['position']
                info_text += f" | Pos: [{pos[0]:.1f}, {pos[1]:.1f}, {pos[2]:.1f}] mm"
            
            cv2.putText(annotated_frame, info_text, (10, 30), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            
            cv2.imshow('Test Kamery', annotated_frame)
            
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
        
        cv2.destroyAllWindows()
        logger.info("Test kamery zakonczony")
    
    def generate_random_position(self):
        """Generuj losową pozycję robota"""
        position = [0.0] * 6
        
        num_axes = random.randint(1, 3)
        axes_to_move = random.sample(range(3), num_axes)
        
        for axis in axes_to_move:
            if axis == 0:  # Oś 1 (lewa/prawa) - silniki 1,2
                val1 = random.uniform(0, abs(Config.MAX_STEPS) * 0.7)
                position[0] = -val1  # Silnik 1
                position[1] = -val1 * Config.GEAR_RATIO  # Silnik 2 (przełożenie)
                
            elif axis == 1:  # Oś 2 (przód/tył) - silniki 3,4
                val2 = random.uniform(0, abs(Config.MAX_STEPS) * 0.7)
                position[2] = -val2  # Silnik 3
                position[3] = -val2 * Config.GEAR_RATIO  # Silnik 4
                
            elif axis == 2:  # Oś 3 (góra/dół) - silniki 5,6
                val3 = random.uniform(0, abs(Config.MAX_STEPS) * 0.7)
                position[4] = -val3  # Silnik 5
                position[5] = -val3 * Config.GEAR_RATIO  # Silnik 6
        
        position = [max(Config.MAX_STEPS, min(0, pos)) for pos in position]
        
        position = [int(round(pos)) for pos in position]
        
        return position
    
    def collect_single_sample(self):
        """Zbierz jedną próbkę danych"""
        try:
            target_position = self.generate_random_position()
            
            if not self.robot.move_to_position(target_position):
                logger.error("Nie udalo sie wykonac ruchu")
                return False
            
            logger.info(f"Czekam {Config.SETTLE_TIME}s na stabilizacje...")
            time.sleep(Config.SETTLE_TIME)
            
            best_pose = None
            attempts = 0
            max_attempts = 10
            
            logger.info("Probuje wykryc markery...")
            while attempts < max_attempts and best_pose is None:
                frame = self.vision.read_frame()
                if frame is None:
                    attempts += 1
                    continue
                
                poses, annotated_frame = self.vision.detect_markers(frame)
                relative_pose = self.vision.calculate_relative_pose(poses)
                
                if relative_pose is not None:
                    best_pose = relative_pose
                    logger.info(f"SUKCES: Wykryto pozycje po {attempts+1} probach")
                    break
                    
                attempts += 1
                time.sleep(0.1)
            
            if best_pose is None:
                logger.warning("Nie udalo sie wykryc pozycji markera")
                return False
            
            data_row = {
                'motor_commands': target_position,
                'position': best_pose['position'].tolist(),
                'quaternion': best_pose['quaternion'].tolist(),
                'timestamp': datetime.now().isoformat()
            }
            
            self.data_buffer.append(data_row)
            
            pos = best_pose['position']
            logger.info(f"PROBKA #{len(self.data_buffer)}: "
                       f"Pozycja [{pos[0]:.1f}, {pos[1]:.1f}, {pos[2]:.1f}] mm")
            
            return True
            
        except Exception as e:
            logger.error(f"Blad zbierania probki: {e}")
            return False
    
    def save_data(self, filename=None):
        """Zapisz zebrane dane do pliku CSV"""
        if not self.data_buffer:
            logger.warning("Brak danych do zapisania")
            return
        
        if filename is None:
            filename = Config.DATA_FILE
        
        try:
            with open(filename, 'w', newline='', encoding='utf-8') as csvfile:
                fieldnames = [
                    'motor1', 'motor2', 'motor3', 'motor4', 'motor5', 'motor6',
                    'pos_x', 'pos_y', 'pos_z',
                    'quat_x', 'quat_y', 'quat_z', 'quat_w',
                    'timestamp'
                ]
                
                writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
                writer.writeheader()
                
                for data in self.data_buffer:
                    row = {}
                    for i, cmd in enumerate(data['motor_commands']):
                        row[f'motor{i+1}'] = cmd
                    
                    # Pozycja
                    row['pos_x'] = data['position'][0]
                    row['pos_y'] = data['position'][1]
                    row['pos_z'] = data['position'][2]
                    
                    # Kwaternion
                    row['quat_x'] = data['quaternion'][0]
                    row['quat_y'] = data['quaternion'][1]
                    row['quat_z'] = data['quaternion'][2]
                    row['quat_w'] = data['quaternion'][3]
                    
                    row['timestamp'] = data['timestamp']
                    
                    writer.writerow(row)
            
            logger.info(f"Zapisano {len(self.data_buffer)} probek do {filename}")
            
        except Exception as e:
            logger.error(f"Blad zapisu: {e}")
    
    def run_collection(self, num_samples=None):
        """Uruchom zbieranie danych"""
        if num_samples is None:
            num_samples = Config.SAMPLES_PER_BATCH
        
        logger.info(f"Rozpoczynam zbieranie {num_samples} probek")
        
        self.running = True
        successful_samples = 0
        failed_samples = 0
        
        try:
            for i in range(num_samples):
                if not self.running:
                    break
                
                logger.info(f"\n--- PROBKA {i+1}/{num_samples} ---")
                
                if self.collect_single_sample():
                    successful_samples += 1
                    
                    if len(self.data_buffer) % 5 == 0:
                        backup_filename = f"backup_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv"
                        self.save_data(backup_filename)
                        logger.info(f"Zapisano backup: {backup_filename}")
                        
                else:
                    failed_samples += 1
                    logger.warning(f"Nieudana probka {i+1}")
                    
                    if failed_samples >= 3:
                        logger.warning("Za duzo bledow - probuje reset")
                        try:
                            self.robot.home()
                            time.sleep(3.0)
                            failed_samples = 0
                        except:
                            logger.error("Reset sie nie udal")
                            break
                
                time.sleep(1.0)
                
        except KeyboardInterrupt:
            logger.info("\nPrzerwano przez uzytkownika")
        
        except Exception as e:
            logger.error(f"Blad krytyczny: {e}")
        
        finally:
            self.running = False
            
            # Powrót do pozycji zerowej
            try:
                logger.info("Powrot do pozycji zerowej...")
                self.robot.home()
            except:
                pass
            
            if self.data_buffer:
                final_filename = f"final_data_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv"
                self.save_data(final_filename)
            
            logger.info(f"PODSUMOWANIE: {successful_samples} udanych, {failed_samples} nieudanych")
    
    def cleanup(self):
        """Wyczyść zasoby"""
        logger.info("Czyszczenie zasobow...")
        self.running = False
        self.robot.disconnect()
        self.vision.release()
        cv2.destroyAllWindows()


def main():
    """Główna funkcja programu"""
    print("CONTINUUM ROBOT DATA COLLECTOR")
    print("=" * 50)
    
    collector = DataCollector()
    
    try:
        collector.initialize()
        
        try:
            num_samples = int(input(f"Ile probek zebrac? (domyslnie {Config.SAMPLES_PER_BATCH}): ") 
                            or Config.SAMPLES_PER_BATCH)
        except ValueError:
            num_samples = Config.SAMPLES_PER_BATCH

        collector.run_collection(num_samples)
        
    except Exception as e:
        logger.error(f"Blad krytyczny: {e}")
        
    finally:
        collector.cleanup()
        logger.info("Zakonczono")

if __name__ == "__main__":
    main()