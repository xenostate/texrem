TexRem — Text Removal API

A web app that detects and removes text from images using OCR and AI inpainting.
Upload an image, the system finds text regions, masks them, and reconstructs
the underlying image content.


TECH STACK

- Python 3.13, FastAPI, Uvicorn
- EasyOCR for text detection
- LaMa (simple-lama-inpainting) for filling in masked regions
- OpenCV + Pillow for image processing
- PyTorch as the ML backend
- Vanilla HTML/CSS/JS frontend (single page, no framework)


PROJECT STRUCTURE

  texrem/
    app.py              FastAPI application, routes, model lifecycle
    inpainter.py        TextRemover class — detection, masking, inpainting pipeline
    requirements.txt    Python dependencies
    static/
      index.html        Web UI — upload, controls, side-by-side preview, download


HOW IT WORKS

1. On startup, the app loads EasyOCR and LaMa models into memory (once).
2. User uploads an image through the web UI or API.
3. EasyOCR scans the image and returns bounding boxes for detected text.
4. Detections below the confidence threshold are discarded.
5. A binary mask is created over the remaining text regions.
6. The mask is dilated (expanded) to cover shadows and edges around letters.
7. LaMa inpaints the masked areas — fills them in based on surrounding pixels.
8. The cleaned image is returned in the chosen format (PNG, JPG, or WebP).


API ENDPOINTS

  GET  /              Serves the frontend HTML page.
  POST /remove-text   Removes text from an uploaded image.
                      Params: image (file), confidence (0.0–1.0, default 0.2),
                      dilate (0–10, default 3), output_format (png/jpg/webp).
                      Returns the cleaned image as binary data.
                      Response headers: X-Texts-Found (count),
                      X-Texts-Removed (comma-separated detected strings).
  POST /detect-text   Detects text without removing it. Same image/confidence
                      params. Returns JSON with count and detection details.
  GET  /health        Returns {"status": "ok", "model_loaded": true/false}.


USER-FACING CONTROLS

  Confidence (0.0–1.0)   How sure the OCR must be that something is text.
                          Lower = more aggressive detection, higher = fewer
                          false positives.
  Dilation (0–10)         How many pixels to expand the mask around each
                          detected region. Higher = removes more surrounding
                          area (good for shadows/outlines).
  Output format           PNG (lossless), JPG (95% quality), WebP (95% quality).


RUNNING LOCALLY

  pip install -r requirements.txt
  uvicorn app:app --host 0.0.0.0 --port 8000

  Then open http://localhost:8000 in a browser.

  GPU is disabled by default (set in app.py on startup). The models run on CPU.


DEPLOYMENT ON A SERVER

  Point your domain's DNS A record to the server IP. Use nginx as a reverse
  proxy in front of uvicorn:

    server {
        server_name texrem.example.com;
        location / {
            proxy_pass http://127.0.0.1:8000;
        }
    }

  Then get SSL with: certbot --nginx -d texrem.example.com

  Multiple domains on the same server just need separate nginx server blocks
  proxying to different ports.


DESIGN NOTES

  - Stateless: no database, no auth, no file storage. Every request is
    independent. The only persistent state is the loaded ML models in memory.
  - No background workers or task queues. Processing happens synchronously
    during the HTTP request.
  - The frontend is a single HTML file with embedded CSS and JS. Dark theme,
    responsive layout, drag-and-drop upload, side-by-side comparison view.
