
import pytesseract
from PIL import Image
from pytesseract import Output


def extract_text(image_path):
    image = Image.open(image_path).convert("RGB")

    data = pytesseract.image_to_data(
        image,
        output_type=Output.DICT
    )

    words = []
    text_parts = []

    for i, word in enumerate(data["text"]):
        word = word.strip()

        if word and int(data["conf"][i]) >= 0:
            words.append({
                "text": word,
                "confidence": float(data["conf"][i]),
                "left": int(data["left"][i]),
                "top": int(data["top"][i]),
                "width": int(data["width"][i]),
                "height": int(data["height"][i])
            })
            text_parts.append(word)

    return {
        "text": " ".join(text_parts),
        "word_boxes": words,
        "image_width": image.width,
        "image_height": image.height
    }
