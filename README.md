# Crop yield model studio

A local browser interface for the trained crop-yield model. It shows the saved
evaluation metrics and diagnostics, and predicts yield from field conditions.
Predictions run on your computer; the app binds to `127.0.0.1`.

## Run

From this project folder, install the web dependency into the project
environment and start the app:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe app.py
```

Open [http://127.0.0.1:5000](http://127.0.0.1:5000) in your browser. Keep the
terminal window open while using the app; stop the local server with `Ctrl+C`.

The app loads `outputs/crop_yield_model.joblib`,
`outputs/metrics.json`, and `outputs/diagnostics.png`. Train the model with
`main.py` first if those files are not present.
