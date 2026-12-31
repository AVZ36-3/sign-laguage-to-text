from django.http import JsonResponse
from django.shortcuts import render
from django.views.decorators.csrf import ensure_csrf_cookie
from django.views.decorators.http import require_GET, require_POST

import config

from .engine import Engine, EngineError

ENGINE = None


def get_engine():
    global ENGINE
    if ENGINE is None:
        ENGINE = Engine()
    return ENGINE


def _num(request, key, cast):
    try:
        return cast(request.GET[key])
    except (KeyError, ValueError):
        return None


def _status():
    e = get_engine()
    e.load_model()
    return {"stub": e.is_stub, "reason": e.stub_reason, "classes": e.classes, "num_hands": config.NUM_HANDS}


@ensure_csrf_cookie
@require_GET
def index(request):
    return render(request, "recognizer/index.html",
                  {"thr": config.CONF_THRESHOLD, "win": config.SMOOTH_WINDOW})


@require_GET
def status(request):
    return JsonResponse(_status())


@require_POST
def frame(request):
    cid = request.GET.get("cid", "default")
    try:
        data = get_engine().process(cid, request.body, _num(request, "thr", float), _num(request, "win", int))
    except EngineError as e:
        return JsonResponse({"ok": False, "error": str(e)}, status=400)
    return JsonResponse(data)


@require_POST
def action(request, name):
    try:
        text = get_engine().action(request.GET.get("cid", "default"), name)
    except EngineError as e:
        return JsonResponse({"ok": False, "error": str(e)}, status=400)
    return JsonResponse({"ok": True, "sentence": text})
