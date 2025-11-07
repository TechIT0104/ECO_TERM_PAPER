import argparse
import os
import time
from watchdog.observers import Observer
from watchdog.events import FileSystemEventHandler
import pandas as pd

from src.pipeline.ingest import load_and_clean
from src.pipeline.nlp import score_texts
from src.pipeline.anomaly import score_anomaly, simple_explanations
from src.pipeline.graph import score_vendor
from src.pipeline.alert import fuse_scores, write_alerts_jsonl, write_alerts_sqlite


class NewFileHandler(FileSystemEventHandler):
    def __init__(self, models_dir: str, out_json: str, out_db: str):
        super().__init__()
        self.models_dir = models_dir
        self.out_json = out_json
        self.out_db = out_db
        self.processed = set()

    def on_created(self, event):
        if event.is_directory:
            return
        if not event.src_path.lower().endswith('.csv'):
            return
        self._process(event.src_path)

    def on_modified(self, event):
        if event.is_directory:
            return
        if not event.src_path.lower().endswith('.csv'):
            return
        # Debounce: skip re-processing too frequently
        if event.src_path in self.processed:
            return
        self._process(event.src_path)

    def _process(self, path: str):
        print(f"[runner] Processing: {path}")
        try:
            df = load_and_clean(path)
            if len(df) == 0:
                print("[runner] No rows after cleaning; skipping")
                return
            nlp_s = score_texts(df.get('text'))
            anom_s = score_anomaly(df)
            vend_s = score_vendor(df)
            fused = fuse_scores(pd.Series(nlp_s, index=df.index), vend_s, anom_s)

            expl = simple_explanations(df)
            alerts = df[["Vendor","Item","ItemDescription","Value","cat1","cat2","route"]].copy()
            alerts["nlp_score"] = nlp_s
            alerts["vendor_score"] = vend_s
            alerts["anomaly_score"] = anom_s
            alerts["risk"] = fused
            for c in expl.columns:
                alerts[c] = expl[c]

            # Append mode for JSONL; replace table for SQLite (or switch to append if preferred)
            os.makedirs(os.path.dirname(self.out_json), exist_ok=True)
            with open(self.out_json, 'a', encoding='utf-8') as f:
                for _, row in alerts.iterrows():
                    f.write(row.to_json() + "\n")
            write_alerts_sqlite(alerts.reset_index(drop=True), self.out_db, table="alerts")
            print(f"[runner] Wrote alerts for {len(alerts)} rows")
            self.processed.add(path)
        except Exception as e:
            print(f"[runner] Error processing {path}: {e}")


def main():
    ap = argparse.ArgumentParser(description="Watch a folder for new CSVs and score alerts")
    ap.add_argument("--watch-dir", required=True, help="Directory to watch for incoming CSV files")
    ap.add_argument("--models-dir", default="models", help="Directory with trained model artifacts")
    ap.add_argument("--out-json", default=os.path.join("outputs", "stream_alerts.jsonl"))
    ap.add_argument("--out-db", default=os.path.join("outputs", "stream_alerts.db"))
    args = ap.parse_args()

    if not os.path.isdir(args.watch_dir):
        print(f"[runner] Creating watch dir: {args.watch_dir}")
        os.makedirs(args.watch_dir, exist_ok=True)

    handler = NewFileHandler(models_dir=args.models_dir, out_json=args.out_json, out_db=args.out_db)
    obs = Observer()
    obs.schedule(handler, args.watch_dir, recursive=False)
    obs.start()
    print(f"[runner] Watching: {args.watch_dir}")
    try:
        while True:
            time.sleep(1)
    except KeyboardInterrupt:
        obs.stop()
    obs.join()


if __name__ == "__main__":
    main()
