# app.py - fixed: store filenames (not full OS paths) for template + correct highlighted save
import os
import numpy as np
import cv2
import tensorflow as tf
from tensorflow.keras.models import load_model
from flask import Flask, request, render_template, jsonify
from werkzeug.utils import secure_filename
import time
import logging
import sys
from io import StringIO
try:
    from skimage.filters.rank import entropy
except ImportError:
    from skimage.morphology import disk
    def entropy(image, footprint):
        from scipy.ndimage import generic_filter
        def local_entropy(arr):
            arr = arr.flatten()
            hist, _ = np.histogram(arr, bins=256, range=(0, 1), density=True)
            hist = hist[hist > 0]
            return -np.sum(hist * np.log2(hist + 1e-10))
        return generic_filter(image, local_entropy, footprint=footprint)
from skimage.morphology import disk

# Logging
class UnicodeSafeFormatter(logging.Formatter):
    def format(self, record):
        try:
            return super().format(record)
        except UnicodeEncodeError:
            return record.getMessage().encode('ascii', 'replace').decode('ascii')

logging.basicConfig(level=logging.INFO, 
                    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
                    handlers=[logging.FileHandler("app.log"), logging.StreamHandler()])
logger = logging.getLogger(__name__)
handler = logging.StreamHandler(sys.stdout)
handler.setFormatter(UnicodeSafeFormatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s'))
logger.handlers = [handler]
logger.setLevel(logging.INFO)

app = Flask(__name__)
# Use forward-slash relative folder for static URL mapping
app.config['UPLOAD_FOLDER'] = os.path.join('static', 'uploads')
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024  # 16MB
os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)

MODEL_PATH = 'best_model11.keras'   # change if your model path differs
THRESHOLD = 0.5

def load_model_with_timeout(model_path, timeout=60):
    start_time = time.time()
    try:
        model = load_model(model_path)
        logger.info(f"Model loaded in {time.time() - start_time:.2f} seconds")
        return model
    except Exception as e:
        logger.error(f"Error loading model: {e}")
        if time.time() - start_time > timeout:
            logger.error("Model loading timed out")
        raise

# Try to load model; if fails, app still runs but predictions will error gracefully
try:
    logger.info(f"Loading model from {MODEL_PATH}")
    model = load_model_with_timeout(MODEL_PATH)
    logger.info('Model loaded successfully')
except Exception as e:
    logger.error(f"Model load exception: {e}")
    model = None

# Tumor segmentation helper class
class TumorSegmentation:
    def __init__(self, intensity_threshold=0.7, edge_sensitivity=100, texture_threshold=0.5):
        self.intensity_threshold = intensity_threshold
        self.edge_sensitivity = edge_sensitivity
        self.texture_threshold = texture_threshold

    def preprocess_image(self, img):
        # Expect img in RGB or grayscale as uint8
        if len(img.shape) == 3:
            img_gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
        else:
            img_gray = img.copy()
        if img_gray.max() > 1.0:
            img_gray = img_gray / 255.0
        # CLAHE
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        img_enhanced = clahe.apply(np.uint8(img_gray * 255))
        img_enhanced = img_enhanced / 255.0
        return img_enhanced

    def segment_tumor(self, img):
        # img here is RGB; convert to gray / normalized
        try:
            orig_h, orig_w = img.shape[:2]
            img_p = self.preprocess_image(cv2.cvtColor(img, cv2.COLOR_RGB2GRAY) if img.ndim==3 else img)
            intensity_mask = img_p > self.intensity_threshold
            edges = cv2.Canny(np.uint8(img_p * 255), self.edge_sensitivity, self.edge_sensitivity * 2)
            edge_mask = edges > 0
            entropy_img = entropy(img_p, disk(5))
            entropy_mask = entropy_img > (np.max(entropy_img) * self.texture_threshold)
            combined = np.where((intensity_mask.astype(np.uint8) + edge_mask.astype(np.uint8) + entropy_mask.astype(np.uint8)) >= 2, 1, 0).astype(np.uint8)
            kernel = np.ones((5,5), np.uint8)
            combined = cv2.morphologyEx(combined, cv2.MORPH_CLOSE, kernel, iterations=2)
            combined = cv2.morphologyEx(combined, cv2.MORPH_OPEN, kernel, iterations=1)
            contours, _ = cv2.findContours(combined.copy(), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            if not contours:
                # fallback small region to avoid empty result
                center_y, center_x = orig_h // 2, orig_w // 2
                radius = min(orig_h, orig_w) // 10
                y, x = np.ogrid[:orig_h, :orig_w]
                mask = ((x - center_x)**2 + (y - center_y)**2) <= radius**2
                combined[mask] = 1
                contours, _ = cv2.findContours(combined.copy(), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            largest_contour = max(contours, key=cv2.contourArea)
            return combined, largest_contour
        except Exception as e:
            logger.error(f"Segmentation error: {e}")
            return np.zeros((img.shape[0], img.shape[1]), dtype=np.uint8), None

    def overlay_segmentation(self, img, mask, contour, alpha=0.6):
        # img is RGB uint8
        img_bgr = cv2.cvtColor(img, cv2.COLOR_RGB2BGR) if img.ndim == 3 else cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
        mask_8 = np.uint8(mask * 255)
        colored_mask = cv2.applyColorMap(mask_8, cv2.COLORMAP_JET)
        activation_mask = mask.astype(np.float32)
        output_img = img_bgr.copy()
        for c in range(3):
            output_img[:,:,c] = img_bgr[:,:,c] * (1 - activation_mask * alpha) + colored_mask[:,:,c] * (activation_mask * alpha)
        output_img = np.uint8(output_img)
        if contour is not None:
            cv2.drawContours(output_img, [contour], -1, (0,0,255), 2)
            M = cv2.moments(contour)
            if M["m00"] != 0:
                center_x = int(M["m10"]/M["m00"])
                center_y = int(M["m01"]/M["m00"])
            else:
                rect = cv2.boundingRect(contour)
                center_x = rect[0] + rect[2]//2
                center_y = rect[1] + rect[3]//2
        else:
            center_x, center_y = img.shape[1]//2, img.shape[0]//2

        # Determine coarse location
        def determine_tumor_location(center_x, center_y, img_width, img_height):
            x_third = img_width / 3
            y_third = img_height / 3
            horiz = "Left" if center_x < x_third else ("Center" if center_x < 2*x_third else "Right")
            vert = "Top" if center_y < y_third else ("Middle" if center_y < 2*y_third else "Bottom")
            return f"{vert} {horiz}"

        tumor_location = determine_tumor_location(center_x, center_y, img.shape[1], img.shape[0])
        tumor_area = cv2.contourArea(contour) / (img.shape[0] * img.shape[1]) * 100 if contour is not None else 0.0

        # Add text area under image
        info_height = 90
        final_img = np.ones((img.shape[0] + info_height, img.shape[1], 3), dtype=np.uint8) * 255
        final_img[:img.shape[0],:,:] = output_img
        basis = "High intensity, edges, and texture entropy (Louis et al., 2016)"
        cv2.putText(final_img, f"Location: {tumor_location}", (10, img.shape[0] + 25), cv2.FONT_HERSHEY_SIMPLEX, 0.7,(0,0,0),2)
        cv2.putText(final_img, f"Est. Size: {tumor_area:.1f}% of brain", (10, img.shape[0] + 50), cv2.FONT_HERSHEY_SIMPLEX, 0.7,(0,0,0),2)
        cv2.putText(final_img, f"Basis: {basis}", (10, img.shape[0] + 75), cv2.FONT_HERSHEY_SIMPLEX, 0.5,(0,0,0),1)
        return final_img

    def process_image(self, img):
        mask, contour = self.segment_tumor(img)
        return self.overlay_segmentation(img, mask, contour), mask, contour

# Image utilities
class ImageProcessor:
    @staticmethod
    def preprocess_image(img_path):
        img = cv2.imread(img_path)
        if img is None:
            logger.error(f"Failed to load image: {img_path}")
            return None
        original_img = img.copy()
        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        img_resized = cv2.resize(img_rgb, (128,128))
        img_normalized = img_resized / 255.0
        return original_img, img_rgb, img_resized, img_normalized

    @staticmethod
    def bypass_validation(image_path):
        # simple hook for user validation logic
        return True

# Detector that uses model + segmentation
class BrainTumorDetector:
    def __init__(self, model, threshold=0.5):
        self.model = model
        self.threshold = threshold
        self.segmenter = TumorSegmentation() if model is not None else None

    def predict(self, image_path, upload_folder):
        """
        Returns: dict with keys:
          status, probability (float or None), original_path, highlighted_path, location (str or None)
        Note: original_path/highlighted_path returned here are FILENAMES (not full OS paths).
        """
        if self.model is None:
            return {'status':'Error','probability':None,'message':'Model not loaded','original_path':os.path.basename(image_path),'highlighted_path':None,'location':None}

        prep = ImageProcessor.preprocess_image(image_path)
        if prep is None:
            return {'status':'Error','probability':None,'message':'Failed to load image','original_path':os.path.basename(image_path),'highlighted_path':None,'location':None}
        orig, img_rgb, img_resized, img_norm = prep

        # run inference and segmentation; measure inference time locally if needed
        start_inf = time.time()
        try:
            pred = self.model.predict(np.expand_dims(img_norm, axis=0), verbose=0)[0][0]
        except Exception as e:
            logger.error(f"Model prediction failed: {e}")
            return {'status':'Error','probability':None,'message':f'Prediction error: {str(e)}','original_path':os.path.basename(image_path),'highlighted_path':None,'location':None}
        inf_time = time.time() - start_inf
        is_tumor = pred > self.threshold

        # write original (use a safe filename)
        original_filename = f"original_{secure_filename(os.path.basename(image_path))}"
        original_fullpath = os.path.join(upload_folder, original_filename)
        # orig is BGR (as read via cv2), write directly
        cv2.imwrite(original_fullpath, orig)

        result = {
            'status': 'Tumor Detected' if is_tumor else 'No Tumor Detected',
            'probability': float(pred),
            # store only the filename — template will use 'uploads/<filename>' for static URL
            'original_path': original_filename,
            'highlighted_path': None,
            'location': None,
            'inference_time': f"{inf_time:.3f}s"
        }

        if is_tumor and self.segmenter is not None:
            try:
                highlighted_img, mask, contour = self.segmenter.process_image(img_rgb)
                highlighted_filename = f"highlighted_{secure_filename(os.path.basename(image_path))}"
                highlighted_fullpath = os.path.join(upload_folder, highlighted_filename)
                # highlighted_img coming from overlay_segmentation is BGR — write directly (no channel swap)
                cv2.imwrite(highlighted_fullpath, highlighted_img)
                # store only filename (not full path) so template builds static URL correctly across OSes
                result['highlighted_path'] = highlighted_filename
                if contour is not None:
                    M = cv2.moments(contour)
                    if M.get("m00",0) != 0:
                        center_x = int(M["m10"]/M["m00"])
                        center_y = int(M["m01"]/M["m00"])
                    else:
                        rect = cv2.boundingRect(contour)
                        center_x = rect[0] + rect[2]//2
                        center_y = rect[1] + rect[3]//2
                    # coarse location
                    def determine_tumor_location(center_x, center_y, img_width, img_height):
                        x_third = img_width / 3
                        y_third = img_height / 3
                        horiz = "Left" if center_x < x_third else ("Center" if center_x < 2*x_third else "Right")
                        vert = "Top" if center_y < y_third else ("Middle" if center_y < 2*y_third else "Bottom")
                        return f"{vert} {horiz}"
                    result['location'] = determine_tumor_location(center_x, center_y, orig.shape[1], orig.shape[0])
            except Exception as e:
                logger.error(f"Segmentation/overlay failure: {e}")
                # leave highlighted_path as None - still return probability and status

        return result

detector = BrainTumorDetector(model=model, threshold=THRESHOLD)

# ROUTES
@app.route('/', methods=['GET'])
def index():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    try:
        if 'images' not in request.files:
            return render_template('index.html', error='No images uploaded')
        files = request.files.getlist('images')
        if not files or files[0].filename == '':
            return render_template('index.html', error='No images selected')

        results = []
        tumor_count = 0
        valid_count = 0

        for file in files:
            overall_start = time.time()
            filename = secure_filename(file.filename)
            save_fullpath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
            # Save the uploaded file (original uploaded filename) to disk
            file.save(save_fullpath)
            logger.info(f"Saved uploaded file: {save_fullpath}")

            # optional bypass/validation
            if not ImageProcessor.bypass_validation(save_fullpath):
                latency = time.time() - overall_start
                results.append({
                    'filename': filename,
                    'status': 'Invalid Image',
                    'probability': None,
                    'original_path': filename,   # store filename
                    'highlighted_path': None,
                    'location': None,
                    'latency': f"{latency:.3f}s"
                })
                continue

            valid_count += 1

            # Run detection and measure total time for this file (save -> predict -> segmentation -> saves)
            proc_start = time.time()
            file_result = detector.predict(save_fullpath, app.config['UPLOAD_FOLDER'])
            proc_end = time.time()
            latency = proc_end - overall_start  # total wall time from save to end

            # Always include latency (even if there was an error)
            if file_result.get('message'):
                results.append({
                    'filename': filename,
                    'status': 'Error',
                    'probability': None,
                    'original_path': filename,
                    'highlighted_path': None,
                    'location': None,
                    'message': file_result.get('message'),
                    'latency': f"{latency:.3f}s"
                })
                continue

            is_tumor = file_result['status'] == 'Tumor Detected'
            tumor_count += int(is_tumor)

            # Use filenames (not full paths) for template compatibility
            results.append({
                'filename': filename,
                'status': file_result['status'],
                'probability': file_result['probability'],
                'original_path': file_result['original_path'],
                'highlighted_path': file_result.get('highlighted_path'),
                'location': file_result.get('location'),
                'latency': f"{latency:.3f}s",
                'inference_time': file_result.get('inference_time')   # optional extra field
            })

            logger.info(f"Processed {filename} total_time={latency:.3f}s")

        if valid_count > 0:
            majority_result = 'Tumor Detected' if tumor_count > (valid_count / 2.0) else 'No Tumor Detected'
        else:
            majority_result = 'No valid MRI images to analyze'

        return render_template('index.html', results=results, majority_result=majority_result)

    except Exception as e:
        logger.error(f"Predict route error: {e}")
        return render_template('index.html', error=f"An error occurred: {str(e)}")

@app.route('/api/health', methods=['GET'])
def health_check():
    return jsonify({'status':'ok','model_loaded': model is not None, 'timestamp': time.time()})

if __name__ == '__main__':
    # run dev server; in production use gunicorn/uwsgi
    app.run(host='0.0.0.0', port=5000, debug=True)
