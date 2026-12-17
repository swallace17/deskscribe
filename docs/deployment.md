# Deploying the service

The reusable manifests contain a Deployment and internal Service. A separate
storage example provides an 80 GiB cache PVC. Credentials and cluster-specific
configuration are supplied by your deployment overlay.

## 1. Prepare a GPU worker

The node needs Linux amd64, working NVIDIA drivers, the NVIDIA Container Toolkit
integrated with the Kubernetes container runtime, and a device plugin that
advertises `nvidia.com/gpu`. Existing workstation drivers can remain installed;
a container does not need a second kernel driver.

Use the upstream instructions for your environment:

- [NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html)
- [NVIDIA Kubernetes device plugin](https://github.com/NVIDIA/k8s-device-plugin)
- [RKE2 GPU runtime support](https://docs.rke2.io/advanced#nvidia-container-runtime-support)

Do not install a duplicate device plugin if the cluster already manages one.
The base references a RuntimeClass named `nvidia`. Change or remove this setting
if your cluster uses a different NVIDIA runtime configuration.

Check that your chosen node advertises a GPU:

```sh
kubectl get node YOUR_GPU_NODE -o jsonpath='{.status.allocatable.nvidia\.com/gpu}'
```

To dedicate a workstation to GPU workloads, optionally label and taint it:

```sh
kubectl label node YOUR_GPU_NODE workload.example.com/transcription=true
kubectl taint node YOUR_GPU_NODE nvidia.com/gpu=present:NoSchedule
```

The base tolerates this GPU taint. Add the label as a node selector in your own
overlay if more than one GPU node exists. These are example labels, not required
project-specific infrastructure.

## 2. Build and select an image

From the repository root:

```sh
export IMAGE=YOUR_REGISTRY/deskscribe:0.2.0
docker buildx build --platform linux/amd64 -t "$IMAGE" --push .
```

This builds from NVIDIA's public CUDA 13 development image and installs both
backends: VibeVoice's PyTorch environment and Nemotron's vLLM environment. It
does not require access to the original deployment's registry. Image builds need
substantial disk space; allow at least 80 GiB of free build storage. Model
weights are not included in the image.

To build one backend only, pass `BACKENDS`. A VibeVoice-only image does not need
`nvcc`, so it can also use a smaller base:

```sh
docker buildx build --platform linux/amd64 -t "$IMAGE" --push \
  --build-arg BACKENDS=vibevoice --build-arg BASE_IMAGE=ubuntu:24.04 .
docker buildx build --platform linux/amd64 -t "$IMAGE" --push \
  --build-arg BACKENDS=nemotron .
```

Nemotron requires a Blackwell GPU and a host NVIDIA driver that supports CUDA 13.

Edit `examples/standalone/kustomization.yaml` so `newName` and `newTag` match your
image. For a private image, add an `imagePullSecrets` reference in your overlay.
An optional manual GitHub Actions workflow can build and publish to GHCR; package
visibility is configured separately from repository visibility. Do not assume
that a GHCR package is anonymously readable until that has been checked.

## 3. Create a namespace and API secret

```sh
kubectl create namespace transcription
openssl rand -hex 32 | tr -d '\n' | \
  kubectl -n transcription create secret generic deskscribe-api \
    --from-file=api_key=/dev/stdin
```

Keep this key private. Supply the same key to Riffado or any other API client.
Existing secret-manager integrations can create the same Secret and field.
No Hugging Face read token is required for the public models used here.

## 4. Deploy and populate the cache

```sh
kubectl apply -k examples/standalone
kubectl -n transcription get pods -l app=deskscribe -w
```

An init container downloads the pinned weights of each installed backend into
the PVC: about 17 GB for VibeVoice with the Qwen tokenizer, and about 21.5 GB for
Nemotron's NVFP4 checkpoint. It downloads **only the tokenizer** from Qwen, not
another set of language-model weights. Subsequent starts reuse the cache. The
volume must be writable by UID/GID 1000. The same volume, mounted at `/cache`,
keeps Nemotron's compiled FlashInfer and vLLM kernels.

```sh
kubectl -n transcription logs deployment/deskscribe -c download-models -f
kubectl -n transcription rollout status deployment/deskscribe --timeout=60m
```

The cache PVC uses your default StorageClass and ReadWriteOnce access. Select
an appropriate storage class for the GPU node. A node-local cache avoids
replicating large model weights but ties the deployment to that machine; a
portable PVC can move with a workload subject to its storage driver's behavior.
For an existing host cache, replace the `model-cache` volume with a hostPath in
your private overlay and pin the deployment to that node. On a hostPath, prepare
permissions on the host; `fsGroup` alone does not reliably fix them.

An already-seeded, offline deployment can omit the init container and use its
existing cache. Check the Qwen tokenizer cache as well as the main models. Keep
model downloads and live inference separate from any offline claims.

## 5. Send a test request

In one terminal:

```sh
kubectl -n transcription port-forward service/deskscribe 18765:80
```

In another:

```sh
export API_KEY="$(kubectl -n transcription get secret deskscribe-api \
  -o jsonpath='{.data.api_key}' | base64 --decode)"
curl --fail http://127.0.0.1:18765/health
curl --fail http://127.0.0.1:18765/v1/audio/transcriptions \
  -H "Authorization: Bearer $API_KEY" \
  -F model=vibevoice-asr \
  -F response_format=verbose_json \
  -F file=@/path/to/conversation.mp3
```

Repeat with `-F model=nemotron-3.5-transcribe` to try Nemotron. Its first request
compiles kernels and can take a long time before transcription starts; follow
`kubectl -n transcription logs deployment/deskscribe -f`. vLLM should report
`quantization=modelopt_mixed` at startup.

## Nemotron settings

These optional environment variables tune the Nemotron backend:

| Variable | Default | Purpose |
| --- | --- | --- |
| `NEMOTRON_GPU_MEMORY_UTILIZATION` | `0.85` | Fraction of total VRAM vLLM may claim; lower it if a desktop session holds VRAM |
| `NEMOTRON_STARTUP_TIMEOUT_SECONDS` | `1800` | Time allowed for vLLM to load and compile |
| `NEMOTRON_REQUEST_TIMEOUT_SECONDS` | `10800` | Time allowed for one chunk |
| `NEMOTRON_VLLM_ARGS` | empty | Extra `vllm serve` arguments, appended last |
| `MAX_JOBS` | `4` | Parallel compilers for FlashInfer's first-run kernel builds; each needs several GiB of memory |
| `NEMOTRON_CHUNK_TARGET_SECONDS` / `NEMOTRON_CHUNK_MAX_SECONDS` | `1800` / `2100` | Long-audio chunk sizes |

vLLM refuses to start if less than the requested fraction of VRAM is free.

The base exposes only a ClusterIP Service. If you add an ingress, provide TLS,
appropriate upload limits, and a response timeout long enough for transcription.
The backend allows up to 1 GiB and six hours of processing; your proxy and client
must have compatible limits. Keep the endpoint on a trusted network unless you
add the operational controls needed for an internet-facing service.

## Pause, resume, and GitOps

```sh
kubectl -n transcription scale deployment/deskscribe --replicas=0
kubectl -n transcription scale deployment/deskscribe --replicas=1
```

Scale-down terminates the worker and releases its GPU reservation. An active
request is interrupted and must be retried from the beginning. Scaling down is
not a durable job suspension mechanism.

ArgoCD self-healing normally restores the declared replica count. If you want
manual pause/resume, configure the Application to ignore `/spec/replicas` for
this Deployment and set `RespectIgnoreDifferences=true`.

Keep your GitOps overlay in a separate deployment repository. Reference this
base by an immutable Git commit, and pin your built image by digest. For example:

```yaml
resources:
  - https://github.com/swallace17/deskscribe//deploy/kubernetes/base?ref=YOUR_COMMIT_SHA
images:
  - name: deskscribe
    newName: YOUR_REGISTRY/deskscribe
    digest: sha256:YOUR_IMAGE_DIGEST
```

Your overlay owns storage, node selection, secret references, ingress, and any
ArgoCD Application. Updating the source repo does not silently update your live
cluster: change the pinned Git revision and image digest intentionally.

## Upgrading from vibevoice-k8s

The project was renamed from vibevoice-k8s. Its Deployment, Service, Secret,
PVC, labels, and image are now named `deskscribe`, and the cache volume is
mounted at `/cache` with the Hugging Face cache in `/cache/huggingface`.
Kubernetes treats renamed resources as new ones. Before applying the new base:

- Create the `deskscribe-api` Secret, reusing your existing key so Riffado keeps
  working, then update Riffado's base URL to the new Service name.
- Either let the new PVC download the weights again, or copy the old cache's
  contents into `huggingface/` on the new volume.
- Delete the old `vibevoice` Deployment and Service so two pods do not compete
  for the GPU. Remove the old PVC once the new deployment works.

The `vibevoice-asr` model ID is unchanged.
