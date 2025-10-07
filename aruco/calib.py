import cv2
import numpy as np
import time

SQUARES_X = 5
SQUARES_Y = 7
SQUARE_LENGTH = 0.035
MARKER_LENGTH = 0.0175
ARUCO_DICT = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_6X6_250)

CAMERA_SOURCE = 0
DESIRED_WIDTH = 1920
DESIRED_HEIGHT = 1080
CAMERA_MATRIX_FILE = f"droidcam_camera_matrixchA_{DESIRED_WIDTH}x{DESIRED_HEIGHT}.npy"
DIST_COEFFS_FILE = f"droidcam_dist_coeffschA_{DESIRED_WIDTH}x{DESIRED_HEIGHT}.npy"


def run_calibration():

    cap = cv2.VideoCapture(CAMERA_SOURCE, cv2.CAP_MSMF)
    if not cap.isOpened():
        print("Blad: Nie mozna otworzyc kamery.")
        return
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, DESIRED_WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, DESIRED_HEIGHT)

    board = cv2.aruco.CharucoBoard(
        (SQUARES_X, SQUARES_Y),
        SQUARE_LENGTH,
        MARKER_LENGTH,
        ARUCO_DICT)

    all_charuco_corners = []
    all_charuco_ids = []

    print("Rozpoczynanie kalibracji. Pokaz plansze do kamery.")
    print("Nacisnij 'c', aby zapisac klatke do kalibracji.")
    print("Nacisnij 'q', aby zakonczyc i przeprowadzic kalibracje.")

    while True:
        ret, frame = cap.read()
        if not ret:
            print("Blad odczytu klatki.")
            break

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        corners, ids, rejected = cv2.aruco.detectMarkers(gray, ARUCO_DICT)

        if ids is not None:
            cv2.aruco.drawDetectedMarkers(frame, corners)

            ret, charuco_corners, charuco_ids = cv2.aruco.interpolateCornersCharuco(
                corners,
                ids,
                gray,
                board)

            if ret and charuco_corners is not None and charuco_ids is not None and len(charuco_corners) > 4:
                cv2.aruco.drawDetectedCornersCharuco(frame, charuco_corners, charuco_ids, (0, 255, 0))

        cv2.putText(frame, f"Zapisanych klatek: {len(all_charuco_ids)}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
        cv2.imshow('Kalibracja', frame)

        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            print("Zakonczono zbieranie klatek.")
            break
        if key == ord('c'):
            if 'charuco_corners' in locals() and charuco_corners is not None:
                all_charuco_corners.append(charuco_corners)
                all_charuco_ids.append(charuco_ids)
                print(f"Klatka zapisana! ({len(all_charuco_ids)})")
            else:
                print("Nie wykryto planszy na tej klatce!")

    cap.release()
    cv2.destroyAllWindows()

    if not all_charuco_ids:
        print("Nie zebrano zadnych klatek. Kalibracja przerwana.")
        return

    print("\nRozpoczynam obliczenia kalibracyjne... To moze potrwac chwile.")

    h, w = gray.shape

    ret, camera_matrix, dist_coeffs, rvecs, tvecs = cv2.aruco.calibrateCameraCharuco(
        all_charuco_corners,
        all_charuco_ids,
        board,
        (w, h),
        None,
        None)

    if ret:
        print("\nKalibracja zakonczona sukcesem!")
        print(f"Blad reprojekcji (im nizszy, tym lepiej): {ret}")
        print("\nMacierz kamery:")
        print(camera_matrix)
        print("\nWspolczynniki dystorsji:")
        print(dist_coeffs)

        np.save(CAMERA_MATRIX_FILE, camera_matrix)
        np.save(DIST_COEFFS_FILE, dist_coeffs)
        print(f"\nWyniki zapisano do plikow: '{CAMERA_MATRIX_FILE}' i '{DIST_COEFFS_FILE}'")
    else:
        print("Kalibracja nie powiodla sie.")


if __name__ == "__main__":
    run_calibration()
