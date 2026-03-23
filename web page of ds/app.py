from flask import Flask, render_template, request
import cv2
import numpy as np
import base64

app = Flask(__name__)

# -------------------------------
# Preprocessing
# -------------------------------
def preprocess(image):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    return gray, blur

# -------------------------------
# Region Detection
# -------------------------------
def detect_regions(image):
    gray, blur = preprocess(image)
    edges = cv2.Canny(blur, 50, 150)

    contours_info = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    contours = contours_info[0] if len(contours_info) == 2 else contours_info[1]

    output = image.copy()
    region_count = 0

    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area > 100:
            region_count += 1
            x, y, w, h = cv2.boundingRect(cnt)
            cv2.rectangle(output, (x, y), (x+w, y+h), (0,255,0), 2)

    return edges, output, region_count

# -------------------------------
# KMeans
# -------------------------------
def kmeans_segmentation(image, k=4):
    pixel_values = image.reshape((-1, 3))
    pixel_values = np.float32(pixel_values)

    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 100, 0.2)

    _, labels, centers = cv2.kmeans(
        pixel_values, k, None, criteria, 10, cv2.KMEANS_RANDOM_CENTERS
    )

    centers = np.uint8(centers)
    segmented = centers[labels.flatten()]
    segmented = segmented.reshape(image.shape)

    return segmented

# -------------------------------
# Convert image to HTML display
# -------------------------------
def image_to_base64(img):
    _, buffer = cv2.imencode('.jpg', img)
    img_base64 = base64.b64encode(buffer).decode('utf-8')
    return img_base64

# -------------------------------
# Home Page
# -------------------------------
@app.route('/', methods=['GET', 'POST'])
def index():
    if request.method == 'POST':
        file = request.files['image']
        if file:
            npimg = np.frombuffer(file.read(), np.uint8)
            image = cv2.imdecode(npimg, cv2.IMREAD_COLOR)

            edges, detected, region_count = detect_regions(image)
            segmented = kmeans_segmentation(image)

            return render_template(
                'index.html',
                original=image_to_base64(image),
                edges=image_to_base64(edges),
                detected=image_to_base64(detected),
                segmented=image_to_base64(segmented),
                count=region_count
            )

    return render_template('index.html')

if __name__ == '__main__':
    app.run(debug=True)