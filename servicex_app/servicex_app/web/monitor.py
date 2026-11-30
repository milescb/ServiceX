from flask import abort, jsonify, render_template, request

from servicex_app import monitoring
from servicex_app.decorators import oauth_required


@oauth_required
def monitor():
    return render_template(
        "monitor.html",
        transforms=monitoring.transform_choices(),
        windows=monitoring.WINDOWS,
        selected=request.args.get("request_id", ""),
        logs_available=monitoring.logs_available(),
    )


@oauth_required
def monitor_overview():
    window = request.args.get("window", 60, type=int)
    return jsonify(monitoring.overview(window))


@oauth_required
def monitor_transform(request_id: str):
    req = monitoring.find_visible_request(request_id)
    if req is None:
        abort(404)
    return jsonify(
        monitoring.transform_detail(
            req,
            stage=request.args.get("stage") or None,
            page=request.args.get("page", 1, type=int),
        )
    )


@oauth_required
def monitor_transforms():
    return jsonify(monitoring.transform_choices())
