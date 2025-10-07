import cv2
import numpy as np
import io
from PIL import Image

from reportlab.pdfgen import canvas
from reportlab.lib.pagesizes import A4
from reportlab.lib.units import mm
from reportlab.lib.utils import ImageReader

SQUARES_X = 5
SQUARES_Y = 7
SQUARE_LENGTH = 0.035
MARKER_LENGTH = 0.0175
ARUCO_DICT = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_6X6_250)
FILENAME = "charuco_board_A4.pdf"

def create_charuco_pdf():

    board = cv2.aruco.CharucoBoard(
        (SQUARES_X, SQUARES_Y),
        SQUARE_LENGTH,
        MARKER_LENGTH,
        ARUCO_DICT)

    dpi = 1200
    board_width_px = int(SQUARES_X * SQUARE_LENGTH * 1000 / 25.4 * dpi)
    board_height_px = int(SQUARES_Y * SQUARE_LENGTH * 1000 / 25.4 * dpi)

    board_image = board.generateImage((board_width_px, board_height_px))

    board_image_rgb = cv2.cvtColor(board_image, cv2.COLOR_BGR2RGB)
    pil_image = Image.fromarray(board_image_rgb)
    img_buffer = io.BytesIO()
    pil_image.save(img_buffer, format='PNG')
    img_buffer.seek(0)

    page_width, page_height = A4
    c = canvas.Canvas(FILENAME, pagesize=A4)

    board_width_mm = SQUARES_X * SQUARE_LENGTH * 1000
    board_height_mm = SQUARES_Y * SQUARE_LENGTH * 1000

    offset_x = (page_width - (board_width_mm * mm)) / 2
    offset_y = (page_height - (board_height_mm * mm)) / 2

    image_for_pdf = ImageReader(img_buffer)

    c.drawImage(
        image_for_pdf,
        x=offset_x,
        y=offset_y,
        width=board_width_mm * mm,
        height=board_height_mm * mm
    )

    c.save()

    print(f"Plansza Charuco zostala pomyslnie zapisana jako '{FILENAME}'")
    print(f"Pamietaj, aby wydrukowac plik w skali 100%!")


if __name__ == "__main__":
    create_charuco_pdf()
