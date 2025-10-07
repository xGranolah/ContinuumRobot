import cv2
import numpy as np
import io
from PIL import Image

from reportlab.pdfgen import canvas
from reportlab.lib.units import mm
from reportlab.lib.utils import ImageReader

MARKER_ID = 50
PHYSICAL_SIZE_MM = 20.0
FILENAME = f"marker_{MARKER_ID}_{int(PHYSICAL_SIZE_MM)}mm.pdf"
ARUCO_DICT = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_6X6_250)

def generate_scaled_marker_pdf():

    marker_pixel_size = 500

    marker_image = cv2.aruco.generateImageMarker(
        dictionary=ARUCO_DICT,
        id=MARKER_ID,
        sidePixels=marker_pixel_size,
        borderBits=1
    )

    pil_image = Image.fromarray(marker_image)
    img_buffer = io.BytesIO()
    pil_image.save(img_buffer, format='PNG')
    img_buffer.seek(0)
    image_for_pdf = ImageReader(img_buffer)

    page_size = (50 * mm, 50 * mm)
    page_width, page_height = page_size
    c = canvas.Canvas(FILENAME, pagesize=page_size)

    marker_width = PHYSICAL_SIZE_MM * mm
    marker_height = PHYSICAL_SIZE_MM * mm

    offset_x = (page_width - marker_width) / 2
    offset_y = (page_height - marker_height) / 2

    c.drawImage(
        image_for_pdf,
        x=offset_x,
        y=offset_y,
        width=marker_width,
        height=marker_height
    )

    c.save()

    print(f"Marker z ID {MARKER_ID} zostal zapisany jako '{FILENAME}'")
    print(f"Zawiera on obrazek wyskalowany do dokladnie {PHYSICAL_SIZE_MM}mm x {PHYSICAL_SIZE_MM}mm.")
    print("Wydrukuj plik w skali 100%!")


if __name__ == "__main__":
    generate_scaled_marker_pdf()
