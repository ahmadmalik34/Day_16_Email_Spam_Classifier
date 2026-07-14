"""Views — the classification-metrics dashboard + a JSON /classify/ endpoint.

Charts are rendered once from the results bundle and cached in memory (keyed by
the results file's mtime), so matplotlib never runs on the hot path more than
once per retrain.
"""
import json

from django.http import JsonResponse
from django.shortcuts import render
from django.views.decorators.csrf import csrf_exempt, ensure_csrf_cookie
from django.views.decorators.http import require_POST

from . import charts, ml

_CHART_CACHE = {'mtime': None, 'charts': None}


def _charts_for(results):
    mtime = ml.RESULTS_PATH.stat().st_mtime if ml.RESULTS_PATH.exists() else 0
    if _CHART_CACHE['mtime'] != mtime:
        _CHART_CACHE['charts'] = charts.all_charts(results)
        _CHART_CACHE['mtime'] = mtime
    return _CHART_CACHE['charts']


@ensure_csrf_cookie
def dashboard(request):
    results = ml.load_results()
    context = {'trained': results is not None, 'samples': ml.SAMPLE_EMAILS}
    if results:
        context.update({
            'results': results,
            'charts': _charts_for(results),
            # Serialised for the client-side threshold slider.
            'test_json': json.dumps(results['test']),
        })
    return render(request, 'classifier/index.html', context)


@csrf_exempt  # stateless, side-effect-free inference → safe to expose for API use
@require_POST
def classify(request):
    """POST {"text": "...", "threshold"?: 0.5} → P(spam) + verdict + tokens."""
    if not ml.MODEL_PATH.exists():
        return JsonResponse(
            {'error': 'Model not trained. Run: python manage.py train'}, status=409)
    try:
        payload = json.loads(request.body or '{}')
        text = str(payload.get('text', '')).strip()
        threshold = payload.get('threshold')
        threshold = None if threshold is None else float(threshold)
    except (ValueError, TypeError) as exc:
        return JsonResponse({'error': f'Bad request ({exc}).'}, status=400)

    if not text:
        return JsonResponse({'error': 'Provide some email text to classify.'}, status=400)

    return JsonResponse(ml.classify_text(text, threshold))
