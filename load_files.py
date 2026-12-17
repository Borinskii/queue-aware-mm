import time
import databento as db

client = db.Historical("YOUR_API")
#your job IDs
job_ids = [
    "YOUR_JOB_IDs",  # December 1-9
    "YOUR_JOB_IDs",  # November 9-25
]

for job_id in job_ids:
    # Wait until the job is processed
    while True:
        state = [j for j in client.batch.list_jobs() if j["id"] == job_id][0]["state"]
        print(job_id, "state:", state)
        if state == "done":
            break
        time.sleep(60)

    # Download all files of this job into data/raw/<job_id>/
    files = client.batch.download(job_id=job_id, output_dir="data/raw")
    for f in files:
        print(f)