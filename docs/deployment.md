# Deploying the service

The reusable manifests contain a Deployment and internal Service. A separate
storage example provides a 30 GiB cache PVC. Credentials and cluster-specific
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
export IMAGE=YOUR_REGISTRY/vibevoice-k8s:0.1.0
docker buildx build --platform linux/amd64 -t "$IMAGE" --push .
```

This builds from a public Python base and downloads CUDA/PyTorch dependencies.
It does not require access to the original deployment's registry. Image builds
need substantial disk space; allow at least 30 GiB of free build storage. The
main VibeVoice weights are not included in the image.

Edit `examples/standalone/kustomization.yaml` so `newName` and `newTag` match your
image. For a private image, add an `imagePullSecrets` reference in your overlay.
An optional manual GitHub Actions workflow can build and publish to GHCR; package
visibility is configured separately from repository visibility. Do not assume
that a GHCR package is anonymously readable until that has been checked.

## 3. Create a namespace and API secret

```sh
kubectl create namespace transcription
openssl rand -hex 32 | tr -d '\n' | \
  kubectl -n transcription create secret generic vibevoice-api \
    --from-file=api_key=/dev/stdin
```

Keep this key private. Supply the same key to Riffado or any other API client.
Existing secret-manager integrations can create the same Secret and field.
No Hugging Face read token is required for the public models used here.

## 4. Deploy and populate the cache

```sh
kubectl apply -k examples/standalone
kubectl -n transcription get pods -l app=vibevoice -w
```

An init container downloads the pinned VibeVoice model and the Qwen tokenizer
into the PVC. This is a large first download. It downloads **only the tokenizer**
from Qwen, not another set of language-model weights. Subsequent starts reuse
the cache. The volume must be writable by UID/GID 1000.

```sh
kubectl -n transcription logs deployment/vibevoice -c download-models -f
kubectl -n transcription rollout status deployment/vibevoice --timeout=60m
```

The cache PVC uses your default StorageClass and ReadWriteOnce access. Select
an appropriate storage class for the GPU node. A node-local cache avoids
replicating large model weights but ties the deployment to that machine; a
portable PVC can move with a workload subject to its storage driver's behavior.
For an existing host cache, replace the `model-cache` volume with a hostPath in
your private overlay and pin the deployment to that node. On a hostPath, prepare
permissions on the host; `fsGroup` alone does not reliably fix them.

An already-seeded, offline deployment can omit the init container and use its
existing cache. Check the Qwen tokenizer cache as well as the main model. Keep
model downloads and live inference separate from any offline claims.

## 5. Send a test request

In one terminal:

```sh
kubectl -n transcription port-forward service/vibevoice 18765:80
```

In another:

```sh
export API_KEY="$(kubectl -n transcription get secret vibevoice-api \
  -o jsonpath='{.data.api_key}' | base64 --decode)"
curl --fail http://127.0.0.1:18765/health
curl --fail http://127.0.0.1:18765/v1/audio/transcriptions \
  -H "Authorization: Bearer $API_KEY" \
  -F model=vibevoice-asr \
  -F response_format=verbose_json \
  -F file=@/path/to/conversation.mp3
```

The base exposes only a ClusterIP Service. If you add an ingress, provide TLS,
appropriate upload limits, and a response timeout long enough for transcription.
The backend allows up to 1 GiB and six hours of processing; your proxy and client
must have compatible limits. Keep the endpoint on a trusted network unless you
add the operational controls needed for an internet-facing service.

## Pause, resume, and GitOps

```sh
kubectl -n transcription scale deployment/vibevoice --replicas=0
kubectl -n transcription scale deployment/vibevoice --replicas=1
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
  - https://github.com/swallace17/vibevoice-k8s//deploy/kubernetes/base?ref=YOUR_COMMIT_SHA
images:
  - name: vibevoice-k8s
    newName: YOUR_REGISTRY/vibevoice-k8s
    digest: sha256:YOUR_IMAGE_DIGEST
```

Your overlay owns storage, node selection, secret references, ingress, and any
ArgoCD Application. Updating the source repo does not silently update your live
cluster: change the pinned Git revision and image digest intentionally.
