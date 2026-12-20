# Vector search on Cloud Run, scaled to zero (2026-12-20)

Until now both vector services ran on the neuralweb VM, every collection held in memory all the time:
`qdrss-vectors` (14 qdrss collections, 1.11M items, 7.8 GB resident) and `askhub-vectors` (NYT Cooking and
Wirecutter, 28k records, 0.8 GB). They are rarely queried, and the VM was out of memory (swap full).
Both move to Cloud Run services that scale to zero, so the cost is per query rather than per GB held.

## Services

| Service | Image | Command | Size | Loads |
|---|---|---|---|---|
| `qdrss-vectors` | `services/qdrss:<commit>` | `qdrss-vectors` | 4 vCPU, 16 GiB | each collection on its first search (`QDRSS_MEMORY_LAZY=1`) from `gs://neuralweb-qdrss-snapshots`, then catches up from Postgres every 5 min |
| `askhub-vectors` | same image | `python -m askhub.vector_service` | 1 vCPU, 4 GiB | both snapshots at start, from `gs://neuralweb-nlweb-recipes` and `gs://neuralweb-nlweb-reviews` |

Both: min instances 0, max 1, request-based billing (CPU throttled outside requests), Direct VPC egress to
the default subnet (private ranges) so `qdrss-vectors` reaches Postgres on 10.128.0.2, ingress all, every
search authorized by the existing shared token (`QDRSS_VECTOR_TOKEN`). Cold start: about 1 s to serve; a first
search waits for its collection (nytnews about 40 s, most under 5 s); askhub about 10 s.

The web app (`qdrss`) points `QDRSS_VECTOR_URL` and `QDRSS_ASKHUB_VECTOR_URL` at the two services and waits up
to `QDRSS_VECTOR_TIMEOUT=180` seconds (was a fixed 10) so a cold load is not cut off.

## Steps

1. Code (this branch): lazy collection loading, configurable client timeout, askhub snapshots from `gs://`.
2. Build the image; deploy both services; check `/health` and a search of every collection.
3. Parity: the same query vectors against the VM and Cloud Run return the same items and scores.
4. Cut over: new revision of `qdrss` with the new URLs and timeout; check the search page and the Cooking and
   Wirecutter tabs.
5. Stop and disable `qdrss-vectors` and `askhub-vectors` on the VM (units and data kept). The nightly timer
   stays: it backs up Postgres and rebuilds the snapshots Cloud Run loads.

## Rollback

`systemctl --user enable --now qdrss-vectors askhub-vectors` on the VM, then route `qdrss` back to its previous
revision (or set the two URLs back to `http://10.128.0.2:8090` and `:8091`).

## Cost

About $0.000136 per second while a 16 GiB instance handles a request; a cold load of nytnews is about $0.005.
Snapshot storage is already paid. Idle: $0.

## Done (2026-12-20)

Image `us-central1-docker.pkg.dev/neuralweb/services/qdrss:8c34da2` (Cloud Build). Deployed with

    COMMON="--region us-central1 --image $IMG --min-instances 0 --max-instances 1 --cpu-throttling --no-cpu-boost \
      --network default --subnet default --vpc-egress private-ranges-only --allow-unauthenticated --ingress all --timeout 300"
    gcloud run deploy qdrss-vectors  $COMMON --cpu 4 --memory 16Gi --concurrency 40 --env-vars-file qv_env.yaml \
      --command python --args="-c,from qdrss.vectors import main; main()"
    gcloud run deploy askhub-vectors $COMMON --cpu 1 --memory 4Gi  --concurrency 40 --env-vars-file av_env.yaml \
      --command python --args=-m,askhub.vector_service

`qv_env.yaml`: the VM's `~/.config/qdrss-vectors.env` with QDRSS_PG_HOST=10.128.0.2, QDRSS_VECTOR_HOST=0.0.0.0,
QDRSS_VECTOR_PORT=8080, QDRSS_SOURCES=sources.yaml, QDRSS_MEMORY_LAZY=1. `av_env.yaml`: ASKHUB_VECTOR_TOKEN (the same
token), ASKHUB_VECTOR_SNAPSHOTS=gs://neuralweb-nlweb-recipes,gs://neuralweb-nlweb-reviews, ASKHUB_VECTOR_HOST=0.0.0.0,
ASKHUB_VECTOR_PORT=8080.

Parity: five qdrss queries (tal, nytnews, npr, cricket, every collection) and one each for Cooking and Wirecutter
returned the same top 10 ids and scores from the VM and from Cloud Run. Cold first searches took 1.5-54 s
(nytnews 54 s, every collection 45 s), warm ones 0.0-0.2 s, as on the VM. Web app revision `qdrss-00082-cjs`
(previous `qdrss-00081-lq7`) answers the All, Cooking and Wirecutter tabs through Cloud Run. The VM units are
stopped and disabled; the VM went from 21 to 13 GB used.
