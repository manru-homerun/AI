# Korean Travel Recommendation

This project uses `uv` for Python environment and dependency management.

## Setup

Install production dependencies only:

```bash
uv sync --no-dev --link-mode=copy
```

Install full local development dependencies, including notebooks, training, PyTorch, and ONNX export:

```bash
uv sync --group dev --link-mode=copy
```

The project targets Python `>=3.9,<3.13`. The local `.python-version` is set to Python `3.9`.

Close running Jupyter kernels before syncing, because Windows can lock packages such as `pyzmq` while a kernel is active.

## Common Commands

Train the shared Next-POI GRU. One run trains the config grid, exports `model.onnx`, and evaluates the exported artifact through the serving runtime. Outputs go to `artifacts\shared_next_poi_gru_experiment\<model-version>`:

```bash
uv run python -m src.preprocess.source_labels
uv run python -m src.training.shared_next_poi_gru --model-version shared-next-poi-gru-v2
```

- `source_labels` writes `data\processed\final\travel_sources.csv`, which tags each travel as AI Hub TL or VL. The default `--split-strategy official` needs this file. It puts VL (and, once service data exists, the most recent service travels) in the test set, and splits the rest into train/valid by user.
- `--split-strategy random` reproduces the notebook's 70/15/15 travel split (`shared-next-poi-gru-v1`).
- `--smoke` runs one config for one epoch as a quick check.
- `split_assignments.csv` in the artifact folder records which travels were used for train, valid, and test.
- `--max-service-share` (default 0.5) caps service travels at that share of the train/valid pool. All AI Hub TL travels are kept, and the oldest service travels are left out first. `--user-added-weight` (default 1.0, off) weights the loss of labels the user added (`itemSource=user_added`).

Add completed service travels from the backend. Put each export pair (`trips_YYYYMMDD.csv`, `trip_items_YYYYMMDD.csv`) in `data\raw\service`, then merge and train on the result:

```bash
uv run python -m src.preprocess.service_data
uv run python -m src.training.shared_next_poi_gru --data-dir data\processed\merged --model-version <name>
```

- Each travel is validated against the CSV spec (area code, persona 1-7, contiguous visit order, item source, ...). An invalid travel is skipped and listed with its reasons in `data\processed\merged\rejected_service_trips.csv`, and the rest of the batch is still merged. Pass `--strict` to make the run fail (exit 1) if any travel is rejected.
- A `tripId` that appears again replaces its earlier copy; the copy with the latest `completedAt` wins. Service IDs get the prefix `svc_`.
- AI Hub `theme` codes and service `travelPersona` are stored together as `travel_persona` (1-7). The mapping lives in `src\preprocess\personas.py`.
- `manifest.json` records `dataset_sha256` (a hash of the four training files), travel counts per source, and rejection counts per field. Training copies the hash and counts into `metrics.json`.

Track runs in MLflow and manage the `shared-next-poi-gru` Model Registry. No MLflow server is needed. The tracking store is one SQLite file that is pulled from and pushed back to `s3://<S3_BUCKET_NAME>/<S3_MLFLOW_PREFIX>mlflow.db`. Artifacts go to `MLFLOW_ARTIFACT_LOCATION`. Settings come from `.env` (`MLFLOW_TRACKING_URI`, `MLFLOW_ARTIFACT_LOCATION`, `MLFLOW_EXPERIMENT_NAME`, `S3_BUCKET_NAME`, `S3_MLFLOW_PREFIX`, and the AWS keys).

```bash
uv run python -m src.training.shared_next_poi_gru --model-version <name> --mlflow
uv run python -m src.training.model_registry list
uv run python -m src.training.model_registry promote --version <n>
uv run python -m src.training.model_registry download --dst <dir>
```

- `--mlflow` logs params, summary metrics (valid/test, popularity baseline, by source, rollout), per-epoch curves, `dataset_sha256`, the git commit, and the whole artifact folder (under `serving/`). It then registers the run as a new version. `--smoke` runs are logged but never registered, and `--no-register` skips registration.
- The `champion` alias marks the version that should be served. Only `promote` moves it, and the command prints the previous champion so you can roll back. To import an artifact folder that was trained without `--mlflow`, such as the notebook's v1, use `register-dir --artifact-dir <dir> [--promote]`.
- Only one writer at a time: if `mlflow.db` changed in S3 during a session, the upload is refused, and the local copy is kept as `mlruns/mlflow.conflict-*.db`.
- The IAM user needs `s3:ListBucket` on the bucket, plus `s3:GetObject` and `s3:PutObject` on the `mlflow/*` objects.

Weekly retraining (`.github/workflows/retrain.yml`) runs every Monday at 03:00 KST and can also be started manually with `workflow_dispatch`. The backend uploads `incoming/trips_YYYYMMDD.csv` and `incoming/trip_items_YYYYMMDD.csv` for each day at 02:00 KST the next day, so a Monday run includes everything through Sunday. Run the same pipeline locally with:

```bash
uv run python -m src.pipelines.retrain --force --dry-run --no-notify
```

1. Download the AI Hub set (`datasets/aihub/final/`) and every batch under `incoming/`. Days in the past week with no batch, and batches missing one file of the pair, are reported as warnings. Keep every batch in `incoming/`, because each run merges all of them from scratch.
2. Merge with `src.preprocess.service_data`. Skip the run when fewer than `RETRAIN_MIN_NEW_TRIPS` (default 100) service travels were added since the last retraining run, whether that run was promoted or held.
3. Train with the official split (test = AI Hub VL + latest service travels).
4. Score the candidate and the `champion` with the serving runtime on the same test rows. Test travels the champion trained or validated on (from its `split_assignments.csv`) are left out.
5. Promote only if every serving gate passes, at least `--min-compare-samples` (default 100) samples remain, and the candidate beats the champion's `masked_mrr@4` by more than `RETRAIN_MIN_IMPROVEMENT` (default 0.0). Otherwise the candidate is still registered, but is held without the alias. `--require-beat-popularity` also holds candidates that do not beat the popularity baseline. Candidates are also held when `poi_coverage@4` (distinct POIs recommended) or `rec_entropy@4` (recommendation entropy) on those rows falls more than `--max-diversity-drop` (default 0.1) below the champion's.
6. Post the decision and key metrics to Discord (`DISCORD_WEBHOOK_URL`). A separate workflow step reports crashes.

GitHub setup: add the secrets `AWS_ACCESS_KEY_ID`, `AWS_SECRET_ACCESS_KEY`, and `DISCORD_WEBHOOK_URL`. Optionally add the repository variables `S3_BUCKET_NAME`, `RETRAIN_MIN_NEW_TRIPS`, and `RETRAIN_MIN_IMPROVEMENT`. CI installs only the `train` dependency group (`uv sync --no-dev --group train`), with CPU-only torch on Linux.

A promotion deploys itself: `retrain.yml` then runs `.github/workflows/deploy-model.yml` for the new version. Run that workflow by hand (`workflow_dispatch`, `version` blank = champion) to redeploy or roll back to any registry version. It shares the `deploy-ec2` concurrency group, so it never overlaps a code deploy.

1. `src.pipelines.package_model` downloads the version (read-only on MLflow), loads it with the serving runtime, and checks a course and a recommendation in every supported area. A model that fails is never sent to EC2. Package one locally with `uv run python -m src.pipelines.package_model [--version <n>]`, which writes `build\model\<release>.tar.gz` and `release.env`.
2. On EC2, `scripts/ec2/model_release.sh deploy` unpacks the package as `models/releases/v<n>-<model_version>`, points `models/current` at it, restarts ai-api, and waits until `/health` reports the new `model_version`. If that fails, it points `current` back at the previous release and restarts ai-api again. A package with missing files is refused before anything changes.
3. `https://<EC2_HOST>/health` is checked on EC2 through nginx, and the result is posted to Discord.

A restart means a few seconds of 502s while ai-api loads (about 7 s measured locally). It needs the same secrets as the code deploy (`EC2_HOST`, `EC2_USER`, `EC2_SSH_KEY`, optional `EC2_APP_DIR`), plus the AWS keys and `DISCORD_WEBHOOK_URL`.

Re-export an existing checkpoint to ONNX:

```bash
uv run python -m src.inference.export_shared_next_poi_gru_onnx --artifact-dir artifacts\shared_next_poi_gru_experiment\shared-next-poi-gru-v1
```

Legacy Tiny GRU and Conditional GRU experiments are kept for comparison only:

```bash
uv run python -m src.training.tiny_gru_experiment --artifact-dir artifacts\tiny_gru_onnx_experiment
uv run python -m src.inference.export_tiny_gru_onnx --artifact-dir artifacts\tiny_gru_onnx_experiment
uv run python -m src.training.conditional_gru_decoder_experiment --artifact-dir artifacts\conditional_gru_decoder_experiment
uv run python -m src.inference.export_conditional_gru_decoder_onnx --artifact-dir artifacts\conditional_gru_decoder_experiment
```

Summarize the Conditional GRU course decoder artifacts:

```bash
uv run python -m src.evaluation.conditional_gru_decoder_eval --artifact-dir artifacts\conditional_gru_decoder_experiment
```

Start Jupyter:

```bash
uv run jupyter notebook
```

Serve the shared ONNX model with FastAPI:

```bash
uv run --no-dev uvicorn src.api.tiny_gru_app:app --host 0.0.0.0 --port 8000
```

When `artifacts\shared_next_poi_gru_experiment\shared-next-poi-gru-v1` contains the exported shared ONNX files, the same FastAPI app serves both `/recommend` and `/generate-course`.
The backend-facing `/generate-course` and `/recommend` endpoints automatically return test data if model artifacts are missing or inference fails.

Generate a travel course with the backend contract body:

```bash
curl -X POST http://127.0.0.1:8000/generate-course \
  -H "Content-Type: application/json" \
  -d '{
    "areaCode": "11000",
    "contentIdList": ["2815426", "2773265"],
    "travelDuration": "2",
    "travelPersona": 3,
    "ageGroup": "30",
    "gender": "남",
    "travelerStyle": "4",
    "preferredArea": ["50110", "26350"],
    "residenceArea": "11000",
    "hasChild": 0,
    "hasElderly": 0,
    "hasDisabled": 0,
    "companionCount": 1
  }'
```

Recommend additional spots with the backend contract body:

```bash
curl -X POST http://127.0.0.1:8000/recommend \
  -H "Content-Type: application/json" \
  -d '{
    "contentIdSequence": ["2815426", "2773265"],
    "areaCode": "11000",
    "travelDuration": "2",
    "travelPersona": 3,
    "ageGroup": "30",
    "gender": "남",
    "travelerStyle": "4",
    "preferredArea": ["50110", "26350"],
    "residenceArea": "11",
    "hasChild": false,
    "hasElderly": false,
    "hasDisabled": false,
    "companionCount": 1
  }'
```

`areaCode` must be one of the supported backend region codes: `11000` Seoul, `41110` Suwon, `28000` Incheon, `30000` Daejeon, `27000` Daegu, `12000` Gwangju, `26000` Busan, or `48120` Changwon. Backend-facing model responses are constrained to the requested region's POI master candidates, with static regional fallback used when the shared runtime is unavailable or inference fails.

`travelPersona` must be an integer from 1 to 7. `ageGroup` is temporarily normalized on the AI server to the model buckets: values below 20 use 20, values from 20 to 59 are floored to their 10-year bucket, and values 60 or above use 60. `preferredArea` must contain one to three 5-digit string codes. `contentIdList` is required for `/generate-course` and is treated as a required POI set, not an ordered prefix, when the shared model is available. If course inference fails, the existing regional fallback still places the validated content IDs first and fills the remainder from the requested `areaCode` region. `/generate-course` creates `travelDuration * 6` POIs, up to 6 POIs per day, and `/recommend` always uses top 4 recommendations on the AI server side.

`hasDisabled`, `hasElderly`, and `hasChild` apply to both endpoints. A POI qualifies only when the KTO barrier-free API (`detailWithTour2`) reports every requested condition. A POI whose lookup fails counts as not qualifying.

- `/recommend` returns only POIs that qualify.
- `/generate-course` looks up the area's model candidates in popularity order, in parallel, and stops once it has found twice as many qualifying POIs as there are open slots. The model then picks from those POIs first. If there are not enough, the rest of the course is filled as usual, so the course always has `travelDuration * 6` POIs.
  - Required `contentIdList` POIs are kept even if they do not qualify. They are logged as `course_accessibility_required_unmet`.
  - A shortage is logged as `course_accessibility_shortage`.
  - The model-free fallback course puts the qualifying POIs from its static list first.
- The lookups in one request stop after 8 seconds, or after 8 failures in a row, so an outage of the barrier-free API adds less than a second to a request.
- Lookup results are cached for 7 days. When `ACCESSIBILITY_CACHE_PATH` is set (Docker Compose sets `/app/cache/accessibility_cache.json` on the `accessibility-cache` volume), the cache is kept in that file. Restarts and deploys then keep it, and at startup a background thread fills it.
  - The thread looks up each area's model candidates one at a time, the most popular first. It only looks up POIs that are missing or expired. Requests are not blocked meanwhile.
  - Without the variable, as in local runs and tests, the cache stays in memory and nothing runs at startup.
- The barrier-free API key allows 1000 calls a day. ai-api stops calling it after `ACCESSIBILITY_DAILY_CALL_BUDGET` calls (default 900), counted per KST day and kept in the cache file. The startup fill uses at most 300 of them.
  - When the budget is used up, or the API reports its own limit (HTTP 429 or code 22), only cached results are used until midnight KST. Expired entries count too.
  - A POI with no cached result does not qualify.
  - Either case is logged and sent to Discord once a day (`accessibility_daily_budget_exhausted`, `accessibility_quota_exceeded`). Grafana shows calls by result (`api_accessibility_api_calls_total`).

## EC2 Docker Deployment

The production deployment uses Nginx, Docker Compose, FastAPI, ONNX Runtime, Prometheus, node_exporter, and Grafana. PyTorch is not installed in the production image.

Target EC2 layout:

```text
/opt/travel-ai/
  releases/
  shared/
  current -> releases/<commit-sha>
  models/
    releases/<model-release>/
    current -> releases/<model-release>
```

The model is not part of the Docker image. Compose mounts `${MODEL_ROOT:-/opt/travel-ai/models}` read-only at `/app/models`, and ai-api loads `/app/models/current`. `current` is a relative symlink, so it also resolves inside the container. Code deploys never change the model. On the first deploy with this layout, `scripts/ec2/model_release.sh bootstrap` seeds `models/` with the repo's `shared-next-poi-gru-v1`; it never touches an existing `current`. Without a model, ai-api still runs: `/ready` returns 503 and the backend endpoints return fallback responses.

Manual first deployment on EC2:

```bash
sudo mkdir -p /opt/travel-ai/releases /opt/travel-ai/shared
sudo chown -R "$USER":"$USER" /opt/travel-ai
cd /opt/travel-ai
```

Copy or unpack a release into `/opt/travel-ai/releases/<commit-sha>`, then:

```bash
MODEL_ROOT=/opt/travel-ai/models sh /opt/travel-ai/releases/<commit-sha>/scripts/ec2/model_release.sh bootstrap /opt/travel-ai/releases/<commit-sha>/artifacts/shared_next_poi_gru_experiment/shared-next-poi-gru-v1 bootstrap-shared-next-poi-gru-v1
ln -sfn /opt/travel-ai/releases/<commit-sha> /opt/travel-ai/current
cd /opt/travel-ai/current
docker compose build ai-api
docker compose up -d
docker compose ps
```

Only Nginx publishes a non-localhost host port:

```text
443 -> nginx
127.0.0.1:3000 -> grafana
ai-api:8000 -> Docker internal network only
prometheus:9090 -> Docker internal network only
node-exporter:9100 -> Docker internal network only
```

Prometheus scrapes targets over the Docker internal `travel-ai` network:

```text
fastapi       -> ai-api:8000/metrics
node-exporter -> node-exporter:9100/metrics
```

Prometheus stores time-series data in the `prometheus-data` Docker volume. The Prometheus UI/API and node_exporter are not published through Nginx or host ports.

`/health` and `/ready` report the served `model_version` (from the artifact's `model_version.json`), and `/metrics` exposes it as `api_model_info{model_version=...} 1`. The Grafana dashboard joins it onto the request metrics to show traffic and p95 latency per model version.

Grafana stores application data in the `grafana-data` Docker volume. Grafana provisioning registers the Prometheus data source at `http://prometheus:9090` and loads the default `Travel AI Operations` dashboard on startup. Grafana is bound to EC2 localhost only; use an SSH tunnel from an operator machine:

```bash
ssh -L 3000:127.0.0.1:3000 <EC2_USER>@<EC2_HOST>
```

Then open `http://127.0.0.1:3000` locally.

TLS certificates are read from the EC2 host and must never be committed:

```text
/etc/letsencrypt/live/13.125.237.207/fullchain.pem
/etc/letsencrypt/live/13.125.237.207/privkey.pem
```

After certificate renewal, reload Nginx:

```bash
docker exec travel-ai-nginx nginx -s reload
```

When switching releases or changing `nginx/nginx.conf`, recreate Nginx so the bind-mounted config points at the current release:

```bash
docker compose up -d --no-deps --force-recreate nginx
docker compose exec nginx nginx -t
```

GitHub Actions deployment does not use a Deploy Key. The workflow checks out the repo inside GitHub Actions, creates a source bundle, uploads it to EC2 over SSH/SCP, switches `/opt/travel-ai/current`, runs Docker Compose, and checks `https://<EC2_HOST>/ready`.

Required GitHub Secrets:

```text
EC2_HOST
EC2_USER
EC2_SSH_KEY
EC2_APP_DIR
GRAFANA_ADMIN_PASSWORD
```

`EC2_APP_DIR` is optional and defaults to `/opt/travel-ai`.
`GRAFANA_ADMIN_PASSWORD` is required because Grafana is configured without a default password fallback.

Security Group baseline:

```text
443: Oracle Backend Public IP/32
22: admin IP/32
8000: no inbound rule
3000: no inbound rule
9090: no inbound rule
9100: no inbound rule
80: only if the active certificate renewal flow needs HTTP-01
```

Deployment verification:

```bash
docker compose ps
docker compose exec nginx nginx -t
curl --fail https://13.125.237.207/ready
curl --head http://127.0.0.1:3000/login
docker compose exec prometheus promtool query instant http://localhost:9090 'up{job="fastapi"}'
docker compose exec prometheus promtool query instant http://localhost:9090 'up{job="node-exporter"}'
docker compose exec prometheus promtool query instant http://localhost:9090 'api_http_requests_total'
docker compose exec prometheus promtool query instant http://localhost:9090 'api_model_info'
docker compose exec prometheus promtool query instant http://localhost:9090 'histogram_quantile(0.95, sum by (le) (rate(api_http_request_duration_seconds_bucket[5m])))'
docker compose exec prometheus promtool query instant http://localhost:9090 'node_cpu_seconds_total'
docker compose exec prometheus promtool query instant http://localhost:9090 'node_memory_MemAvailable_bytes'
docker compose exec prometheus promtool query instant http://localhost:9090 'node_disk_io_time_seconds_total'
docker compose exec prometheus promtool query instant http://localhost:9090 'node_filesystem_avail_bytes'
docker compose exec prometheus promtool query instant http://localhost:9090 'node_network_receive_bytes_total'
docker compose exec prometheus promtool query instant http://localhost:9090 'node_load1'
```

## Dependency Layout

- Project dependencies are production-serving dependencies and do not include PyTorch.
- The `dev` dependency group contains training, notebook, CatBoost, PyTorch, and ONNX export dependencies.
- Existing `requirements.txt` and `requirements-production.txt` are kept as legacy fallback files for now.
