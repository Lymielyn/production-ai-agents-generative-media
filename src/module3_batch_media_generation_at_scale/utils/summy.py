from unittest.mock import patch
import json

captured = []

def fake_cli(*args):
    captured.append(args)
    if "--dry-run" in args:
        return "{}"
    if "get" in args:
        return json.dumps({"status": {"state": "COMPLETED"}})
    return json.dumps({"metadata": {"id": "dryrun-job-id"}})

# Point batch.folder to a temp dir so you don't pollute your real run folder
orig_folder = batch.folder
batch.folder = Path("/tmp/spotbatch_dryrun")
batch.folder.mkdir(parents=True, exist_ok=True)

try:
    with patch("utils.batch_jobs.cli", side_effect=fake_cli), \
         patch("utils.stop_resume.cli", side_effect=fake_cli):
        job_id = submit_pausing_worker(batch, "first", animals[:5], pause_after=2)
finally:
    batch.folder = orig_folder

for call in captured:
    print(" ".join(repr(a) for a in call))