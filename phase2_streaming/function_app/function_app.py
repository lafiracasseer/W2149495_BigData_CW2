import json, logging
import azure.functions as func

app = func.FunctionApp()
LOW_THRESHOLD = 0.0   # coursework threshold, NOT an observed operational policy

@app.blob_trigger(arg_name="blob", path="stream-output/window/{name}",
                  connection="AzureWebJobsStorage",
                  source=func.BlobSource.EVENT_GRID)
def validate_window(blob: func.InputStream):
    alerts = 0
    for line in blob.read().decode("utf-8").splitlines():
        if not line.strip():
            continue
        try:
            rec = json.loads(line)
        except json.JSONDecodeError:
            logging.error(json.dumps({"event": "bad_json", "blob": blob.name}))
            continue
        avg = rec.get("AvgMetricValue")
        if avg is not None and avg < LOW_THRESHOLD:
            alerts += 1
            logging.warning(json.dumps({
                "event": "LOW_SATISFACTION_ALERT", "category": rec.get("category"),
                "window_end": rec.get("window_end"), "avg": avg,
                "threshold": LOW_THRESHOLD, "blob": blob.name}))
    logging.info(json.dumps({"event": "blob_processed", "blob": blob.name, "alerts": alerts}))
