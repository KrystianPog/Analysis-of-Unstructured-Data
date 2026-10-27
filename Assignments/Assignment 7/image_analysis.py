import cv2
import os
import pytesseract

from cv2.typing import MatLike


def get_text_roi(path_to_image: str, min_area: int = 1000) -> tuple[MatLike, list]:
    """Extract text ROIs."""
    image = cv2.imread(path_to_image)

    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)

    _, thresh = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)

    #Find contours
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (15, 5))
    morphed = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, kernel)
    contours, _ = cv2.findContours(morphed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    rois = []
    i = 0
    for cnt in contours:
        x, y, w, h = cv2.boundingRect(cnt)
        area = w * h

        if area > min_area:
            roi = thresh[y:y+h, x:x+w]
            rois.append(roi)

            #Draw rectangle for visualization
            cv2.rectangle(image, (x, y), (x+w, y+h), (0, 255, 0), 2)

            text_pos = (x + 5, y + 20)
            cv2.putText(image, str(i), text_pos, cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)

            i += 1

    return image, rois


def text_from_roi(roi: MatLike) -> str:
    """Extract text from ROI using Tesseract OCR."""
    text = pytesseract.image_to_string(roi)

    return text.strip()


def image_text_recognition(folder_path: str) -> None:
    """Extract text from images in given folder."""

    for i, file in enumerate(os.listdir(folder_path)):
        path_to_image = os.path.join(folder_path, file)

        result_img, text_rois = get_text_roi(path_to_image)
        cv2.imwrite(f"ROIs/image_{i}_roi.jpeg", result_img)

        with open(f"text/image_{i}_text.txt", "w", encoding="utf-8") as text_file:
            for j, roi in enumerate(text_rois):
                text = text_from_roi(roi)

                if text:
                    text_file.write(f"\nROI {j}:\n{text_from_roi(roi)}\n")


if __name__ == "__main__":
    folder_path = "images/"

    if os.name == "nt":
        pytesseract.pytesseract.tesseract_cmd = r"C:\Program Files\Tesseract-OCR\tesseract.exe"

    image_text_recognition(folder_path=folder_path)
