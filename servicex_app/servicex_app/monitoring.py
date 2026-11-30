# Copyright (c) 2026, IRIS-HEP
# All rights reserved.
#
# Redistribution and use in source and binary forms, with or without
# modification, are permitted provided that the following conditions are met:
#
# * Redistributions of source code must retain the above copyright notice, this
#   list of conditions and the following disclaimer.
#
# * Redistributions in binary form must reproduce the above copyright notice,
#   this list of conditions and the following disclaimer in the documentation
#   and/or other materials provided with the distribution.
#
# * Neither the name of the copyright holder nor the names of its
#   contributors may be used to endorse or promote products derived from
#   this software without specific prior written permission.
#
# THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
# AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
# IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
# DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE
# FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
# DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
# SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
# CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
# OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
# OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
"""
Queries behind the Monitor page. File progress and step timings come from the
transformer sidecar's log lines in log_messages (requires Vector transformer
logging); completed/failed counts come from TransformationResult.
"""

from datetime import datetime, timedelta, timezone
from math import ceil
from typing import Iterable, Optional

from flask import current_app, session
from sqlalchemy import Float, Integer, and_, case, cast, func, literal, select, text

from servicex_app.models import (
    DatasetFile,
    LogMessage,
    TransformRequest,
    TransformStatus,
    TransformationResult,
    UserModel,
    db,
)

# Sidecar log messages, matched verbatim, and the stage each one starts
SIDECAR_MESSAGES = {
    "got transform request.": "received",
    "trying to transform file": "transforming",
    "Science container completed with status failure.": "replica_failed",
    "Science container completed with status success.": "transformed",
    "Uploading file to object store.": "uploading",
    "File uploaded to object store.": "uploaded",
    "File processed.": "processed",
}
SIDECAR_COMPONENT = "transformer_sidecar"

STAGES = {
    "queued": "Queued",
    "received": "Picked up",
    "transforming": "Reading & transforming",
    "replica_failed": "Retrying replica",
    "transformed": "Post-processing",
    "uploading": "Uploading",
    "uploaded": "Reporting",
    "processed": "Reporting",
    "failed": "Failed",
    "complete": "Complete",
}
IN_FLIGHT_STAGES = (
    "received",
    "transforming",
    "replica_failed",
    "transformed",
    "uploading",
    "uploaded",
    "processed",
)

STEPS = {
    "transform": "Read & transform",
    "post": "Post-process / convert",
    "upload": "Upload",
    "report": "Report",
}

ACTIVE_STATUSES = (
    TransformStatus.submitted,
    TransformStatus.pending_lookup,
    TransformStatus.lookup,
    TransformStatus.running,
)
WINDOWS = (15, 60, 360, 1440)  # minutes
BUCKETS = 60
MAX_TIMING_FILES = 20000


def _utc(value: Optional[datetime]) -> Optional[datetime]:
    """Naive datetimes in this schema are UTC."""
    if value is None:
        return None
    if isinstance(value, str):  # sqlite returns aggregated timestamps as text
        value = datetime.fromisoformat(value)
    if value.tzinfo is None:
        return value.replace(tzinfo=timezone.utc)
    return value.astimezone(timezone.utc)


def _iso(value) -> Optional[str]:
    value = _utc(value)
    return value.isoformat() if value else None


def _seconds(later, earlier) -> Optional[float]:
    later, earlier = _utc(later), _utc(earlier)
    if later is None or earlier is None:
        return None
    return max((later - earlier).total_seconds(), 0.0)


def _sees_everything() -> bool:
    if not current_app.config.get("ENABLE_AUTH"):
        return True
    return bool(session.get("admin"))


def visible_requests():
    query = TransformRequest.query
    if not _sees_everything():
        query = query.filter(TransformRequest.submitted_by == session.get("user_id"))
    return query


def find_visible_request(request_id: str) -> Optional[TransformRequest]:
    return visible_requests().filter_by(request_id=request_id).one_or_none()


def logs_available() -> bool:
    return bool(current_app.config.get("TRANSFORMER_VECTOR_ENABLED"))


def _file_id_col():
    return LogMessage.extra["file_id"].as_string()


def _has_file_id():
    # Must match the ix_log_messages_file_progress predicate exactly for Postgres
    # to use the index; SQLAlchemy's JSON accessor would add a CAST.
    if db.engine.dialect.name == "postgresql":
        return text("(log_messages.extra ->> 'file_id') IS NOT NULL")
    return _file_id_col().isnot(None)


def _sidecar_rows(request_ids: Iterable[str]):
    return and_(
        LogMessage.request_id.in_(list(request_ids)),
        _has_file_id(),
        LogMessage.component == SIDECAR_COMPONENT,
        LogMessage.message.in_(list(SIDECAR_MESSAGES)),
    )


def _stage_of_message():
    return case(
        *[(LogMessage.message == m, literal(s)) for m, s in SIDECAR_MESSAGES.items()],
        else_=literal(None),
    )


def _stage_rank():
    """Breaks ties between log lines with the same timestamp."""
    order = list(dict.fromkeys(SIDECAR_MESSAGES.values()))
    return case(
        *[
            (LogMessage.message == m, order.index(s))
            for m, s in SIDECAR_MESSAGES.items()
        ],
        else_=-1,
    )


def _latest_file_stage(request_id: str):
    file_id = cast(_file_id_col(), Integer)
    ranked = (
        select(
            file_id.label("file_id"),
            _stage_of_message().label("stage"),
            LogMessage.timestamp.label("stage_time"),
            func.row_number()
            .over(
                partition_by=file_id,
                order_by=(LogMessage.timestamp.desc(), _stage_rank().desc()),
            )
            .label("rn"),
        )
        .where(_sidecar_rows([request_id]))
        .subquery()
    )
    return select(ranked).where(ranked.c.rn == 1).subquery()


def _latest_attempt(request_id: str):
    file_id = cast(_file_id_col(), Integer)
    ranked = (
        select(
            file_id.label("file_id"),
            LogMessage.extra["input_path"].as_string().label("input_path"),
            func.row_number()
            .over(partition_by=file_id, order_by=LogMessage.timestamp.desc())
            .label("rn"),
        )
        .where(
            _sidecar_rows([request_id]),
            LogMessage.message == "trying to transform file",
        )
        .subquery()
    )
    return select(ranked).where(ranked.c.rn == 1).subquery()


def _file_pods(request_id: str):
    return (
        select(
            cast(_file_id_col(), Integer).label("file_id"),
            func.max(LogMessage.extra[("place", "pod")].as_string()).label("pod"),
            func.count()
            .filter(LogMessage.message == "trying to transform file")
            .label("attempts"),
        )
        .where(_sidecar_rows([request_id]))
        .group_by(cast(_file_id_col(), Integer))
        .subquery()
    )


def _file_stage_rows(req: TransformRequest):
    latest = _latest_file_stage(req.request_id)
    pods = _file_pods(req.request_id)
    attempt = _latest_attempt(req.request_id)
    stage = case(
        (TransformationResult.transform_status == "success", literal("complete")),
        (TransformationResult.transform_status.isnot(None), literal("failed")),
        (latest.c.stage.isnot(None), latest.c.stage),
        else_=literal("queued"),
    )
    return (
        select(
            DatasetFile.id.label("file_id"),
            DatasetFile.paths.label("paths"),
            stage.label("stage"),
            latest.c.stage_time,
            attempt.c.input_path,
            pods.c.pod,
            pods.c.attempts,
            TransformationResult.transform_time,
            TransformationResult.total_events,
            TransformationResult.total_bytes,
        )
        .select_from(DatasetFile)
        .outerjoin(
            TransformationResult,
            and_(
                TransformationResult.file_id == DatasetFile.id,
                TransformationResult.request_id == req.request_id,
            ),
        )
        .outerjoin(latest, latest.c.file_id == DatasetFile.id)
        .outerjoin(pods, pods.c.file_id == DatasetFile.id)
        .outerjoin(attempt, attempt.c.file_id == DatasetFile.id)
        .where(DatasetFile.dataset_id == req.did_id)
        .subquery()
    )


def file_stage_counts(req: TransformRequest) -> dict:
    rows = _file_stage_rows(req)
    counts = {key: 0 for key in STAGES}
    for stage, n in db.session.execute(
        select(rows.c.stage, func.count()).group_by(rows.c.stage)
    ):
        counts[stage] = counts.get(stage, 0) + n
    counts["uploaded"] += counts.pop("processed", 0)
    return counts


def file_list(
    req: TransformRequest, stage: Optional[str], page: int, per_page: int = 50
) -> dict:
    rows = _file_stage_rows(req)
    order = case(
        *[(rows.c.stage == s, i) for i, s in enumerate(IN_FLIGHT_STAGES)],
        (rows.c.stage == "queued", 20),
        (rows.c.stage == "failed", 21),
        else_=22,
    )
    query = select(rows)
    if stage == "uploaded":
        query = query.where(rows.c.stage.in_(["uploaded", "processed"]))
    elif stage:
        query = query.where(rows.c.stage == stage)
    total = db.session.execute(
        select(func.count()).select_from(query.subquery())
    ).scalar_one()
    page = max(page, 1)
    files = []
    for r in db.session.execute(
        query.order_by(order, rows.c.stage_time.desc(), rows.c.file_id)
        .limit(per_page)
        .offset((page - 1) * per_page)
    ).mappings():
        paths = (r["paths"] or "").split(",")
        current = r["input_path"] or paths[0]
        files.append(
            {
                "file_id": r["file_id"],
                "path": current,
                "replicas": len([p for p in paths if p]),
                "attempt": r["attempts"],
                "via_xcache": current.count("root://") > 1,
                "pod": r["pod"],
                "stage": r["stage"],
                "stage_label": STAGES.get(r["stage"], r["stage"]),
                "stage_time": _iso(r["stage_time"]),
                "transform_time": r["transform_time"],
                "total_events": r["total_events"],
                "total_bytes": r["total_bytes"],
            }
        )
    return {"files": files, "page": page, "per_page": per_page, "total": total}


def _file_steps(request_ids: list, since: Optional[datetime] = None) -> list:
    """Seconds spent in each of STEPS for every file the sidecar finished."""
    if not request_ids:
        return []
    msg = LogMessage.message
    ts = LogMessage.timestamp

    def first(m):
        return func.min(case((msg == m, ts)))

    def last(m):
        return func.max(case((msg == m, ts)))

    file_id = cast(_file_id_col(), Integer)
    query = (
        select(
            LogMessage.request_id,
            file_id.label("file_id"),
            func.max(
                case(
                    (
                        msg == "got transform request.",
                        LogMessage.extra[("place", "pod")].as_string(),
                    )
                )
            ).label("pod"),
            first("got transform request.").label("received"),
            first("trying to transform file").label("first_try"),
            func.max(
                case(
                    (
                        msg.in_(
                            [
                                "Science container completed with status success.",
                                "Science container completed with status failure.",
                            ]
                        ),
                        ts,
                    )
                )
            ).label("verdict"),
            last("Uploading file to object store.").label("upload_start"),
            last("File uploaded to object store.").label("uploaded"),
            func.max(
                case(
                    (
                        msg == "File uploaded to object store.",
                        cast(LogMessage.extra["elapsed"].as_string(), Float),
                    )
                )
            ).label("upload_elapsed"),
            last("File processed.").label("processed"),
        )
        .where(_sidecar_rows(request_ids))
        .group_by(LogMessage.request_id, file_id)
    )
    processed_at = last("File processed.")
    query = query.having(processed_at.isnot(None))
    since = _utc(since)
    if since is not None:
        query = query.having(processed_at >= since)
    query = query.order_by(processed_at.desc()).limit(MAX_TIMING_FILES)
    out = []
    for r in db.session.execute(query).mappings():
        processed = _utc(r["processed"])
        verdict = r["verdict"]
        upload_start = r["upload_start"]
        uploaded = r["uploaded"]
        upload = r["upload_elapsed"]
        if upload is None:
            upload = _seconds(uploaded, upload_start) or 0.0
        out.append(
            {
                "request_id": r["request_id"],
                "file_id": r["file_id"],
                "pod": r["pod"] or "unknown",
                "end": processed,
                "total": _seconds(processed, r["received"]),
                "transform": _seconds(verdict, r["first_try"]) or 0.0,
                "post": _seconds(upload_start or processed, verdict) or 0.0,
                "upload": upload,
                "report": _seconds(processed, uploaded or upload_start or verdict)
                or 0.0,
            }
        )
    return out


def _bucket_index(when: datetime, start: datetime, size: int) -> int:
    return int((when - start).total_seconds() // size)


def throughput(request_ids: list, start: datetime, end: datetime) -> dict:
    start, end = _utc(start), _utc(end)
    size = max(ceil((end - start).total_seconds() / BUCKETS), 5)
    n = BUCKETS
    labels = [_iso(start + timedelta(seconds=i * size)) for i in range(n)]

    files_ok, files_failed = [0] * n, [0] * n
    events, out_bytes = [0] * n, [0] * n
    results = (
        db.session.query(
            TransformationResult.created_at,
            TransformationResult.transform_status,
            TransformationResult.total_events,
            TransformationResult.total_bytes,
        )
        .filter(
            TransformationResult.request_id.in_(request_ids),
            TransformationResult.created_at >= start.replace(tzinfo=None),
            TransformationResult.created_at <= end.replace(tzinfo=None),
        )
        .all()
        if request_ids
        else []
    )
    for created, status, ev, nbytes in results:
        i = _bucket_index(_utc(created), start, size)
        if not 0 <= i < n:
            continue
        if status == "success":
            files_ok[i] += 1
            events[i] += ev or 0
            out_bytes[i] += nbytes or 0
        else:
            files_failed[i] += 1

    step_seconds = {k: [0.0] * n for k in STEPS}
    pods = {}
    steps = _file_steps(request_ids, since=start)
    for f in steps:
        i = _bucket_index(f["end"], start, size)
        if 0 <= i < n:
            for k in STEPS:
                step_seconds[k][i] += f[k]
        pod = pods.setdefault(
            f["pod"], {"pod": f["pod"], "files": 0, **{k: 0.0 for k in STEPS}}
        )
        pod["files"] += 1
        for k in STEPS:
            pod[k] += f[k]

    pod_list = sorted(pods.values(), key=lambda p: -p["files"])
    for p in pod_list:
        p["avg_seconds"] = sum(p[k] for k in STEPS) / p["files"] if p["files"] else 0

    totals_steps = {k: sum(step_seconds[k]) for k in STEPS}
    return {
        "start": _iso(start),
        "end": _iso(end),
        "bucket_seconds": size,
        "labels": labels,
        "files_completed": files_ok,
        "files_failed": files_failed,
        "events": events,
        "bytes": out_bytes,
        "step_seconds": step_seconds,
        "step_totals": totals_steps,
        "files_timed": len(steps),
        "pods": pod_list,
        "totals": {
            "files_completed": sum(files_ok),
            "files_failed": sum(files_failed),
            "events": sum(events),
            "bytes": sum(out_bytes),
        },
    }


def _request_json(req: TransformRequest, user_name: Optional[str] = None) -> dict:
    return {
        "request_id": req.request_id,
        "title": req.title,
        "did": req.did,
        "status": req.status.string_name,
        "active": not req.status.is_complete,
        "submitted_by": user_name,
        "submit_time": _iso(req.submit_time),
        "finish_time": _iso(req.finish_time),
        "files": req.files,
        "files_completed": req.files_completed,
        "files_failed": req.files_failed,
    }


def transform_choices(limit: int = 50) -> list:
    rows = (
        visible_requests()
        .outerjoin(UserModel, UserModel.id == TransformRequest.submitted_by)
        .add_columns(UserModel.name)
        .order_by(TransformRequest.submit_time.desc())
        .limit(limit)
        .all()
    )
    return [_request_json(req, name) for req, name in rows]


def overview(window_minutes: int) -> dict:
    if window_minutes not in WINDOWS:
        window_minutes = 60
    end = datetime.now(timezone.utc)
    start = end - timedelta(minutes=window_minutes)
    start_naive = start.replace(tzinfo=None)

    active = visible_requests().filter(TransformRequest.status.in_(ACTIVE_STATUSES))
    recent_ids = {
        rid
        for (rid,) in db.session.query(TransformationResult.request_id)
        .filter(TransformationResult.created_at >= start_naive)
        .distinct()
    }
    if not _sees_everything():
        own = {
            r for (r,) in visible_requests().with_entities(TransformRequest.request_id)
        }
        recent_ids &= own
    active_reqs = active.all()
    request_ids = sorted(recent_ids | {r.request_id for r in active_reqs})

    running = []
    for req in active_reqs:
        item = _request_json(req)
        item["stage_counts"] = file_stage_counts(req)
        running.append(item)

    return {
        "window_minutes": window_minutes,
        "logs_available": logs_available(),
        "stage_labels": STAGES,
        "step_labels": STEPS,
        "active": running,
        "throughput": throughput(request_ids, start, end),
    }


def transform_detail(
    req: TransformRequest, stage: Optional[str] = None, page: int = 1
) -> dict:
    if stage and stage not in STAGES:
        stage = None
    start = _utc(req.submit_time)
    end = _utc(req.finish_time) or datetime.now(timezone.utc)
    if end <= start:
        end = start + timedelta(seconds=BUCKETS)
    return {
        "logs_available": logs_available(),
        "stage_labels": STAGES,
        "step_labels": STEPS,
        "request": _request_json(req),
        "stage_counts": file_stage_counts(req),
        "stage_filter": stage,
        "file_page": file_list(req, stage, page),
        "throughput": throughput([req.request_id], start, end),
    }
