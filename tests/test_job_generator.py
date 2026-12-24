import tempfile
from pathlib import Path

from src.scheduling.job_generator import load_jobs


def test_load_jobs_accepts_external_workload_csv():
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / "workload.csv"
        path.write_text(
            "job_id,arrival,duration,power_kw,flexible,slack\n"
            "1,10,4,20,True,24\n"
            "2,20,2,10,False,0\n",
            encoding="utf-8",
        )

        jobs = load_jobs(path, n_hours=100)

    assert len(jobs) == 2
    assert jobs["duration"].tolist() == [4, 2]
    assert jobs["power_kw"].tolist() == [20.0, 10.0]
