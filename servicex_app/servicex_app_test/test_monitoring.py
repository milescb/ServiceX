import uuid
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest
from flask import url_for

from servicex_app import monitoring
from servicex_app.models import (
    Dataset,
    DatasetFile,
    DatasetStatus,
    LogMessage,
    TransformRequest,
    TransformStatus,
    TransformationResult,
    UserModel,
    db,
)
from servicex_app_test.web.web_test_base import WebTestBase

T0 = datetime(2026, 11, 30, 12, 0, 0, tzinfo=timezone.utc)
POD_A = "transformer-req-1-abc"
POD_B = "transformer-req-1-def"


def _log(request_id, file_id, message, at, **extra):
    return LogMessage(
        id=str(uuid.uuid4()),
        timestamp=T0 + timedelta(seconds=at),
        level="INFO",
        level_no=20,
        logger="root",
        instance="servicex",
        component="transformer_sidecar",
        message=message,
        request_id=request_id,
        extra={"file_id": file_id, **extra},
    )


def _science(request_id, file_id, message, at):
    return LogMessage(
        id=str(uuid.uuid4()),
        timestamp=T0 + timedelta(seconds=at),
        level="INFO",
        level_no=20,
        logger="science",
        instance="servicex",
        component="science",
        message=message,
        request_id=request_id,
        extra={"file_id": file_id, "place": {"pod": POD_B}},
    )


def _sidecar_run(request_id, file_id, pod, until, start=0.0, replicas=None):
    """The log lines the sidecar writes for one file, up to (and incl.) `until`."""
    replicas = replicas or [f"root://site/f{file_id}.root"]
    steps = [
        ("got transform request.", 0, {"place": {"pod": pod}, "replicas": replicas}),
        ("trying to transform file", 1, {"input_path": replicas[0]}),
        ("Science container completed with status success.", 11, {}),
        ("Uploading file to object store.", 13, {"object_name": "x"}),
        ("File uploaded to object store.", 16, {"elapsed": 2.5}),
        ("File processed.", 17, {"user": 1.0}),
    ]
    rows = []
    for message, offset, extra in steps:
        rows.append(_log(request_id, file_id, message, start + offset, **extra))
        if message == until:
            break
    return rows


class TestMonitoring(WebTestBase):
    @pytest.fixture(autouse=True)
    def allowed_images(self, monkeypatch):
        monkeypatch.setenv("ALLOWED_IMAGE_PREFIXES", '["sslhep/"]')

    @pytest.fixture
    def client(self):
        return self._test_client({"TRANSFORMER_VECTOR_ENABLED": True})

    @pytest.fixture
    def data(self, client):
        with client.application.app_context():
            ds = Dataset(
                name="rucio://scope:ds",
                last_used=T0,
                did_finder="rucio",
                lookup_status=DatasetStatus.complete,
            )
            owner = UserModel(name="Other", email="o@example.com", sub="other")
            db.session.add_all([ds, owner])
            db.session.flush()
            files = [
                DatasetFile(
                    dataset_id=ds.id, paths=f"root://site/f{i}.root", adler32="x"
                )
                for i in range(4)
            ]
            # file 2 has two replicas, so its retry can be seen
            files[2].paths = "root://site/f2.root,root://other/f2.root"
            db.session.add_all(files)
            db.session.flush()
            f = [x.id for x in files]

            req = TransformRequest(
                request_id="req-1",
                title="My transform",
                did=ds.name,
                did_id=ds.id,
                submit_time=T0.replace(tzinfo=None),
                result_destination="object-store",
                result_format="parquet",
                status=TransformStatus.running,
                files=4,
                files_completed=1,
                files_failed=0,
            )
            other = TransformRequest(
                request_id="req-2",
                did=ds.name,
                did_id=ds.id,
                submit_time=T0.replace(tzinfo=None),
                result_destination="object-store",
                result_format="parquet",
                status=TransformStatus.complete,
                submitted_by=owner.id,
            )
            db.session.add_all([req, other])

            rows = []
            # file 0: fully processed and reported
            rows += _sidecar_run("req-1", f[0], POD_A, until="File processed.")
            # file 1: in the middle of uploading
            rows += _sidecar_run(
                "req-1", f[1], POD_B, until="Uploading file to object store.", start=5
            )
            # file 2: first replica failed, waiting to try the second
            rows += [
                _log("req-1", f[2], "got transform request.", 3, place={"pod": POD_A}),
                _log(
                    "req-1",
                    f[2],
                    "trying to transform file",
                    4,
                    input_path="root://xcache:1094//root://site/f2.root",
                ),
                _log(
                    "req-1", f[2], "Science container completed with status failure.", 9
                ),
            ]
            # file 3: no lines at all -> still queued
            # science output with a matching message must be ignored
            rows.append(
                LogMessage(
                    id=str(uuid.uuid4()),
                    timestamp=T0 + timedelta(seconds=30),
                    level="INFO",
                    level_no=20,
                    component="science",
                    message="File processed.",
                    request_id="req-1",
                    extra={},
                )
            )
            db.session.add_all(rows)
            db.session.add(
                TransformationResult(
                    file_id=f[0],
                    request_id="req-1",
                    file_path="root://site/f0.root",
                    transform_status="success",
                    transform_time=17,
                    total_events=1000,
                    total_bytes=2048,
                    created_at=(T0 + timedelta(seconds=17)).replace(tzinfo=None),
                )
            )
            db.session.commit()
            yield {"files": f, "owner": owner.id}

    def test_stage_counts(self, client, data):
        with client.application.app_context():
            req = TransformRequest.lookup("req-1")
            counts = monitoring.file_stage_counts(req)
        assert counts["complete"] == 1
        assert counts["uploading"] == 1
        assert counts["replica_failed"] == 1
        assert counts["queued"] == 1
        assert sum(counts.values()) == 4

    def test_file_list_puts_in_flight_first(self, client, data):
        f = data["files"]
        with client.application.app_context():
            req = TransformRequest.lookup("req-1")
            page = monitoring.file_list(req, stage=None, page=1)
        assert page["total"] == 4
        stages = [x["stage"] for x in page["files"]]
        assert stages == ["replica_failed", "uploading", "queued", "complete"]

        retrying = page["files"][0]
        assert retrying["file_id"] == f[2]
        assert retrying["pod"] == POD_A
        assert retrying["attempt"] == 1
        assert retrying["replicas"] == 2
        assert retrying["via_xcache"] is True

        done = page["files"][3]
        assert done["total_events"] == 1000
        assert done["pod"] == POD_A

    def _start_file_3(self, client, data, science_lines):
        "`science_lines` are (file index, message, time)"
        f3 = data["files"][3]
        with client.application.app_context():
            db.session.add_all(
                _sidecar_run("req-1", f3, POD_B, "trying to transform file", start=20)
                + [
                    _science("req-1", data["files"][i], m, at)
                    for i, m, at in science_lines
                ]
            )
            db.session.commit()
            req = TransformRequest.lookup("req-1")
            return monitoring.file_list(req, stage=None, page=1)["files"]

    def test_running_file_stage_from_science_output(self, client, data):
        files = self._start_file_3(
            client,
            data,
            [
                (1, "Package.EventLoop        INFO    Processing events 0-10", 10),
                (3, "Compile", 22),
                (3, "-- Configuring done (2.2s)", 23),
                (3, "Transform a file root://site/f3.root -> /out/f3", 30),
                (3, "Package.EventLoop        INFO    Opening file root://x", 31),
                (3, "ToolSvc.TauGNN_v0        INFO    Loading network", 32),
                # another file's output, read after file 3 started
                (1, "Package.EventLoop        INFO    Processing events 0-10", 33),
            ],
        )
        running = next(f for f in files if f["file_id"] == data["files"][3])
        assert running["stage"] == "opening"
        assert running["stage_label"] == "Opening input"
        assert running["stage_time"] == (T0 + timedelta(seconds=31)).isoformat()

    def test_running_file_progress(self, client, data):
        files = self._start_file_3(
            client,
            data,
            [
                (1, "ServiceX progress: 900/900 events, 9.0 MB read", 10),
                (3, "Compile", 22),
                (3, "ServiceX progress: 1/1000 events, 0.5 MB read", 40),
                (3, "ServiceX progress: 501/1000 events, 50.5 MB read", 50),
                # file 1's last line, read after file 3's
                (1, "ServiceX progress: 1000/1000 events, 10.0 MB read", 51),
            ],
        )
        running = next(f for f in files if f["file_id"] == data["files"][3])
        assert running["stage"] == "processing"
        assert running["progress"] == {
            "time": (T0 + timedelta(seconds=50)).isoformat(),
            "events": 501,
            "total": 1000,
            "mb_read": 50.5,
            "events_per_second": pytest.approx(50.0),
            "mb_per_second": pytest.approx(5.0),
        }
        done = next(f for f in files if f["file_id"] == data["files"][0])
        assert done["progress"] is None

    def test_running_file_first_progress_line(self, client, data):
        "One progress line (uproot: no other markers) gives no rates yet"
        files = self._start_file_3(
            client,
            data,
            [
                (1, "ServiceX progress: 900/900 events, 9.0 MB read", 22),
                (3, "ServiceX progress: 100/1000 events, 2.0 MB read", 25),
            ],
        )
        running = next(f for f in files if f["file_id"] == data["files"][3])
        assert running["stage"] == "processing"
        assert running["progress"]["events"] == 100
        assert running["progress"]["events_per_second"] is None

    def test_running_file_without_science_markers(self, client, data):
        files = self._start_file_3(
            client,
            data,
            [(1, "Package.EventLoop        INFO    Processing events 0-10", 22)],
        )
        running = next(f for f in files if f["file_id"] == data["files"][3])
        assert running["stage"] == "transforming"
        assert running["stage_time"] == (T0 + timedelta(seconds=21)).isoformat()

    def test_file_resources(self, client, data):
        files = self._start_file_3(
            client,
            data,
            [
                (
                    0,
                    "ServiceX resources: elapsed_ms=10000 cpu_ms=9000 rx_bytes=20000000",
                    12,
                ),
                (
                    3,
                    "ServiceX resources: elapsed_ms=30000 cpu_ms=20000 rx_bytes=9000000",
                    51,
                ),
                (
                    3,
                    "ServiceX resources: elapsed_ms=60000 cpu_ms=20500 rx_bytes=9500000",
                    81,
                ),
                (
                    3,
                    "ServiceX resources: elapsed_ms=90000 cpu_ms=21000 rx_bytes=19000000",
                    111,
                ),
            ],
        )
        running = next(f for f in files if f["file_id"] == data["files"][3])
        assert running["attempt_started"] == (T0 + timedelta(seconds=21)).isoformat()
        assert running["resources"] == {
            "elapsed": 90.0,
            "window": 60.0,
            "cpu_percent": pytest.approx(100 / 60),
            "mb_per_second": pytest.approx(1 / 6),
            "state": "io",
        }
        done = next(f for f in files if f["file_id"] == data["files"][0])
        assert done["resources"]["cpu_percent"] == pytest.approx(90)
        assert done["resources"]["mb_per_second"] == pytest.approx(2)
        assert done["resources"]["state"] == "cpu"

    def test_stalled_file(self, client, data):
        files = self._start_file_3(
            client,
            data,
            [
                (
                    3,
                    "ServiceX resources: elapsed_ms=5000 cpu_ms=3000 rx_bytes=500000",
                    26,
                ),
                (
                    3,
                    "ServiceX resources: elapsed_ms=65000 cpu_ms=4000 rx_bytes=600000",
                    86,
                ),
            ],
        )
        running = next(f for f in files if f["file_id"] == data["files"][3])
        assert running["resources"]["state"] == "stalled"
        assert running["progress"] is None

    def test_idle_file_not_stalled_within_window(self, client, data):
        files = self._start_file_3(
            client,
            data,
            [(3, "ServiceX resources: elapsed_ms=20000 cpu_ms=0 rx_bytes=0", 41)],
        )
        running = next(f for f in files if f["file_id"] == data["files"][3])
        assert running["resources"]["state"] == "io"

    def test_file_resources_without_cpu(self, client, data):
        files = self._start_file_3(
            client,
            data,
            [(3, "ServiceX resources: elapsed_ms=20000 rx_bytes=4000000", 41)],
        )
        running = next(f for f in files if f["file_id"] == data["files"][3])
        assert running["resources"]["cpu_percent"] is None
        assert running["resources"]["mb_per_second"] == pytest.approx(0.2)
        assert running["resources"]["state"] is None

    def test_file_list_stage_filter(self, client, data):
        with client.application.app_context():
            req = TransformRequest.lookup("req-1")
            page = monitoring.file_list(req, stage="queued", page=1)
        assert page["total"] == 1
        assert page["files"][0]["file_id"] == data["files"][3]
        assert page["files"][0]["pod"] is None

    def test_step_timings(self, client, data):
        with client.application.app_context():
            steps = monitoring._file_steps(["req-1"])
        # only file 0 has finished processing
        assert len(steps) == 1
        s = steps[0]
        assert s["pod"] == POD_A
        assert s["transform"] == pytest.approx(10.0)  # 1s -> 11s
        assert s["post"] == pytest.approx(2.0)  # 11s -> 13s
        assert s["upload"] == pytest.approx(2.5)  # logged elapsed
        assert s["report"] == pytest.approx(1.0)  # 16s -> 17s
        assert s["total"] == pytest.approx(17.0)

    def test_throughput(self, client, data):
        with client.application.app_context():
            tp = monitoring.throughput(["req-1"], T0, T0 + timedelta(minutes=10))
        assert tp["bucket_seconds"] == 10
        assert len(tp["labels"]) == monitoring.BUCKETS
        assert tp["files_completed"][1] == 1  # finished at +17s
        assert tp["totals"] == {
            "files_completed": 1,
            "files_failed": 0,
            "events": 1000,
            "bytes": 2048,
        }
        assert tp["step_seconds"]["transform"][1] == pytest.approx(10.0)
        assert tp["pods"] == [
            {
                "pod": POD_A,
                "files": 1,
                "transform": pytest.approx(10.0),
                "post": pytest.approx(2.0),
                "upload": pytest.approx(2.5),
                "report": pytest.approx(1.0),
                "avg_seconds": pytest.approx(15.5),
            }
        ]

    def test_transform_endpoint(self, client, data):
        response = client.get(
            url_for("monitor-transform", request_id="req-1", stage="queued")
        )
        assert response.status_code == 200
        body = response.json
        assert body["request"]["title"] == "My transform"
        assert body["stage_filter"] == "queued"
        assert body["file_page"]["total"] == 1
        assert body["logs_available"] is True

    def test_transform_endpoint_unknown_request(self, client, data):
        response = client.get(url_for("monitor-transform", request_id="nope"))
        assert response.status_code == 404

    def test_overview_endpoint(self, client, data):
        response = client.get(url_for("monitor-overview", window=15))
        assert response.status_code == 200
        body = response.json
        assert body["window_minutes"] == 15
        assert [r["request_id"] for r in body["active"]] == ["req-1"]
        assert body["active"][0]["stage_counts"]["uploading"] == 1

    def test_page_renders(self, client, data):
        response = client.get(url_for("monitor", request_id="req-1"))
        assert response.status_code == 200
        html = response.data.decode()
        assert 'value="req-1" selected' in html
        assert "Transformer log shipping is off" not in html

    def test_page_warns_without_transformer_logs(self):
        client = self._test_client({"TRANSFORMER_VECTOR_ENABLED": False})
        response = client.get(url_for("monitor"))
        assert response.status_code == 200
        assert "Transformer log shipping is off" in response.data.decode()

    def test_non_admin_sees_only_own_requests(self, client, data):
        client.application.config["ENABLE_AUTH"] = True
        with client.application.test_request_context():
            from flask import session

            session["is_authenticated"] = True
            session["user_id"] = data["owner"]
            session["admin"] = False
            assert monitoring.find_visible_request("req-1") is None
            assert monitoring.find_visible_request("req-2") is not None
            session["admin"] = True
            assert monitoring.find_visible_request("req-1") is not None


def test_sidecar_still_logs_the_messages_monitor_reads():
    """monitoring.SIDECAR_MESSAGES must match the sidecar's log messages."""
    source = (
        Path(__file__).resolve().parents[2]
        / "transformer_sidecar/src/transformer_sidecar/transformer.py"
    )
    if not source.exists():
        pytest.skip("transformer_sidecar source not available")
    text = source.read_text()
    for message in monitoring.SIDECAR_MESSAGES:
        if message.startswith("Science container completed with status "):
            # status comes from the science container's watch.sh
            assert '"Science container completed with status %s"' in text
        else:
            assert f'"{message}"' in text, message
    watch = source.parents[2] / "scripts/watch.sh"
    assert '"success."' in watch.read_text()
    assert '"failure."' in watch.read_text()


def test_uproot_raw_transformer_prints_progress_line():
    """monitoring.PROGRESS_PREFIX must match the uproot-raw transformer's output."""
    source = (
        Path(__file__).resolve().parents[2]
        / "code_generator_raw_uproot/servicex/raw_uproot_code_generator"
        / "request_translator.py"
    )
    if not source.exists():
        pytest.skip("code_generator_raw_uproot source not available")
    assert f'f"{monitoring.PROGRESS_PREFIX}{{{{' in source.read_text()
