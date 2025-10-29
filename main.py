import tkinter as tk
from PIL import Image, ImageDraw, ImageOps, ImageFilter
import numpy as np
from tensorflow import keras
import os

# Load model once
model = keras.models.load_model("digit_recognizer.keras")

CANVAS_SIZE = 200
BRUSH_RADIUS = 12  # big enough to survive resize

root = tk.Tk()
root.title("Digit Recognizer")

canvas = tk.Canvas(root, width=CANVAS_SIZE, height=CANVAS_SIZE, bg='white')
canvas.pack()

# Hidden PIL image we draw into (white background)
pil_image = Image.new("L", (CANVAS_SIZE, CANVAS_SIZE), 255)  # 'L' grayscale, 255=white
draw = ImageDraw.Draw(pil_image)

last_x, last_y = None, None

def draw_on_canvas(e):
    global last_x, last_y
    x, y = e.x, e.y
    if last_x is None:
        last_x, last_y = x, y
    # draw oval on visible canvas
    canvas.create_oval(x - BRUSH_RADIUS, y - BRUSH_RADIUS, x + BRUSH_RADIUS, y + BRUSH_RADIUS, fill='black', outline='black')
    # draw line on PIL image (so strokes are connected)
    draw.line([last_x, last_y, x, y], fill=0, width=BRUSH_RADIUS*2)
    # also draw endpoint circle to make ends round
    draw.ellipse([x - BRUSH_RADIUS, y - BRUSH_RADIUS, x + BRUSH_RADIUS, y + BRUSH_RADIUS], fill=0)
    last_x, last_y = x, y

def reset_last(event):
    global last_x, last_y
    last_x, last_y = None, None

canvas.bind("<B1-Motion>", draw_on_canvas)
canvas.bind("<ButtonRelease-1>", reset_last)
canvas.bind("<Button-1>", draw_on_canvas)

def clear_canvas():
    global pil_image, draw
    canvas.delete("all")
    pil_image = Image.new("L", (CANVAS_SIZE, CANVAS_SIZE), 255)
    draw = ImageDraw.Draw(pil_image)
    result_label.config(text="Draw a digit")

def preprocess_pil_for_mnist(img, size=28, pad=4, debug_path="debug_28.png"):
    """
    img: PIL grayscale image 'L' with white background (255) and black strokes (0)
    returns: numpy array shape (1,28,28,1), normalized [0,1]
    Also writes a debug_28.png (what model sees) to disk.
    """
    # Ensure grayscale
    img = img.convert("L")
    # Invert: MNIST is white digit (bright) on black background, so invert
    img = ImageOps.invert(img)

    # Convert to numpy and threshold
    arr = np.array(img)
    # Threshold to binarize small noise
    thresh = 30
    bw = arr > thresh

    if bw.sum() == 0:
        # empty drawing
        empty = np.zeros((size, size, 1), dtype=np.float32)
        Image.fromarray((empty.squeeze()*255).astype(np.uint8)).save(debug_path)
        return empty

    coords = np.argwhere(bw)
    y0, x0 = coords.min(axis=0)
    y1, x1 = coords.max(axis=0)
    cropped = img.crop((x0, y0, x1+1, y1+1))

    # Resize keeping aspect ratio to 20x20 box
    target = size - 2*pad  # 28 - 8 = 20
    w, h = cropped.size
    if w > h:
        new_w = target
        new_h = max(1, int(round(target * h / w)))
    else:
        new_h = target
        new_w = max(1, int(round(target * w / h)))
    resized = cropped.resize((new_w, new_h), resample=Image.BILINEAR)

    # Center into 28x28 black background
    new_img = Image.new('L', (size, size), 0)  # black background (MNIST style before normalization)
    x_offset = (size - new_w) // 2
    y_offset = (size - new_h) // 2
    new_img.paste(resized, (x_offset, y_offset))

    # Small blur to reduce aliasing (optional)
    new_img = new_img.filter(ImageFilter.GaussianBlur(radius=0.5))

    # Save debug image so you can inspect what the model sees
    new_img.save(debug_path)

    arr = np.array(new_img).astype(np.float32) / 255.0
    arr = arr.reshape(1, size, size, 1)
    return arr

def predict_digit():
    # Use the internal PIL image (no ImageGrab)
    img = pil_image.copy()
    # Save full canvas for debugging optionally
    if not os.path.exists("debug"):
        os.makedirs("debug")
    img.save("debug/canvas_capture.png")

    x = preprocess_pil_for_mnist(img, debug_path="debug/camera_ready_28.png")
    # Sanity print shapes
    print("Input shape to model:", x.shape, "min/max:", x.min(), x.max())

    preds = model.predict(x)
    digit = int(np.argmax(preds[0]))
    conf = float(np.max(preds[0]))
    result_label.config(text=f"Prediction: {digit}  (conf: {conf:.3f})")
    print("Predictions vector:", preds[0])
    print("Saved debug image: debug/camera_ready_28.png and debug/canvas_capture.png")

# Buttons and label
btn_frame = tk.Frame(root)
btn_frame.pack()
tk.Button(btn_frame, text="Predict", command=predict_digit).grid(row=0, column=0, padx=6)
tk.Button(btn_frame, text="Clear", command=clear_canvas).grid(row=0, column=1, padx=6)

result_label = tk.Label(root, text="Draw a digit", font=("Arial", 14))
result_label.pack(pady=6)

root.mainloop()
