# TomatoCare — Render deployment

This is a Flask website for your uploaded 10-class PyTorch tomato-leaf model.

## Model details verified from your checkpoint
- Best checkpoint epoch: 23
- Validation accuracy recorded in checkpoint: 98.3%
- Input image size: 160 x 160
- Classes: 10

The uploaded `best_tomato_model.pth` is used. It is the best-validation checkpoint, not `last_checkpoint.pth`.
The reported validation accuracy is from your notebook's validation split; real-world performance may differ.

## Local run
1. Install Python 3.11 or 3.12.
2. Run `pip install -r requirements.txt`.
3. Run `python app.py`.
4. Open http://127.0.0.1:10000

## Deploy on Render
1. Extract this ZIP.
2. Push all files and folders to a GitHub repository.
3. In Render, choose New + → Web Service and connect that repository.
4. Runtime: Python.
5. Build command: `pip install -r requirements.txt`
6. Start command: `gunicorn app:app --workers 1 --threads 2 --timeout 120`
7. Deploy.

`render.yaml` and `Procfile` are included. If Render's dashboard asks for commands, use the commands above.

## Notes
- The model runs on CPU on Render; no GPU is needed for inference.
- Upload limit: 8 MB; accepted formats: JPG, JPEG, PNG, WEBP.
- `/health` is a health-check endpoint.
- Keep one Gunicorn worker on small instances to reduce RAM use.
- The prediction is an AI estimate, not a confirmed agricultural diagnosis.
