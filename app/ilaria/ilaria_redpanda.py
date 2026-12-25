"""Native Redpanda 22000 Hz profile. See redpanda22/UPSTREAM.txt."""
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.request

APP = Path(__file__).resolve().parents[1]
ENGINE = APP / "redpanda22"
WORK = APP / "logs" / "redpanda22"
DEPS = APP / "assets" / "redpanda22" / "packages"
EMBED = {
    "contentvec": ("d8dd400e054ddf4e6be75dab5a2549db748cc99e756a097c496c099f65a4854e",
                   "2ddde063b795d38d9051a7215a092fecf4cfe148b54251e38de51d88d356898b"),
    "spin-v2": ("9a9ac0be326057b17607a988be497793817f8274e987cf691a1b61192510f823",
                "8d3fbf68edffae2afafaa9083002fdb53a8ccc5fe1c0b6af5f0db1bd9f7fad61"),
}
CORE = {
    "G_latest(1).pth": "896c2341b638c6e0d66293bbeb437849506afde6474c11317cb665fd22ccc883",
    "D_2333333(4).pth": "338bfacc5a16938eb7aa68acce90ddd782aa42b4f006f65c794edd1e2946181b",
}
CONFIG = [513,32,192,192,768,2,6,3,0,"1",[3,7,11],[[1,3,5]]*3,[11,5,2,2],512,[22,10,4,4]]


def ensure_packages():
    import zipfile
    archive = ENGINE / "packages-win310.zip"
    if os.name != "nt" or not archive.is_file() or DEPS.is_dir():
        return
    if sys.version_info[:2] != (3, 10):
        raise RuntimeError("The bundled 22k dependencies require Windows Python 3.10.")
    if digest(archive) != "931966077421549bb8c8d79d0b3b8276f916daa7886546d40d9bbe588315057c":
        raise RuntimeError("Redpanda dependencies failed verification. Reinstall the 3.1.0 update.")
    DEPS.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=DEPS.parent) as tmp:
        stage = Path(tmp) / "pkg"
        with zipfile.ZipFile(archive) as z:
            z.extractall(stage)
        try:
            stage.rename(DEPS)
        except FileExistsError:
            if not DEPS.is_dir():
                raise


def activate():
    ensure_packages()
    for path in (ENGINE, DEPS):
        if str(path) not in sys.path:
            sys.path.insert(0, str(path))


def generator(c):
    activate()
    from rvc.algorithm.synthesizers import Synthesizer
    name = c.get("embedder_model")
    n = c["weight"]["emb_g.weight"].shape[0]
    if (name not in EMBED or c.get("feature_fingerprint") != name
            or c.get("feature_output") != "last_hidden_state" or c.get("feature_dim") != 768
            or c.get("sr") not in (22000,"22000","22k") or c.get("version") != "v2"
            or c.get("f0") != 1 or c.get("vocoder") != "HiFi-GAN"
            or c.get("speakers_id", n) != n or not 1 <= n <= 65536
            or list(c["config"]) != CONFIG + [n,256,22000]):
        raise ValueError("Expected a Redpanda 22000 Hz v2 HiFi-GAN NSF export with matching feature metadata.")
    model = Synthesizer(*c["config"], use_f0=True, text_enc_hidden_dim=768, vocoder="HiFi-GAN")
    del model.enc_q
    from ilaria_vocoder import weights_for_runtime
    model.load_state_dict(weights_for_runtime(c["weight"]), strict=True)
    model.float().eval()
    model.remove_weight_norm()
    return model


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(4194304), b""):
            h.update(chunk)
    return h.hexdigest()


def verified(path, checksum, url=None, local=None):
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=path.parent) as tmp:
            part = Path(tmp) / "download"
            if local and local.is_file() and digest(local) == checksum:
                try:
                    os.link(local, part)
                except OSError:
                    shutil.copyfile(local, part)
            elif url:
                with urllib.request.urlopen(url, timeout=90) as response, part.open("wb") as stream:
                    shutil.copyfileobj(response, stream, 1048576)
            else:
                raise ValueError("Missing or incompatible asset: " + path.name)
            if digest(part) != checksum:
                raise ValueError("SHA-256 mismatch: " + path.name)
            if not path.exists():
                part.rename(path)
    if digest(path) != checksum:
        raise ValueError("SHA-256 mismatch. Check " + str(path))
    return path


def embedding_path(name, download=False):
    if name not in EMBED:
        raise ValueError("Unsupported Redpanda embedder.")
    base = WORK / "models" / "embedders" / name
    for filename, checksum in zip(("pytorch_model.bin","config.json"), EMBED[name]):
        url = f"https://huggingface.co/IAHispano/Applio/resolve/main/Resources/embedders/{name}/{filename}"
        verified(base / filename, checksum, url if download else None,
                 APP / "assets/hubert/embedders" / name / filename)
    return base


def get_embedder(name):
    yield "Checking " + name + "..."
    embedding_path(name, True)
    yield name + " is ready for Redpanda 22 kHz."


class Features:
    def __init__(self, name, device):
        activate()
        import torch
        from transformers import HubertConfig, HubertModel
        try:
            folder = embedding_path(name)
        except ValueError as exc:
            raise ValueError("Open Training > Redpanda 22 kHz, choose " + name + " and click Get Embedder. " + str(exc)) from exc
        cfg = HubertConfig.from_json_file(str(folder / "config.json"))
        self.model = HubertModel(cfg)
        state = torch.load(folder / "pytorch_model.bin", map_location="cpu", weights_only=True)
        self.model.load_state_dict({k:v for k,v in state.items() if not k.startswith("final_proj.")}, strict=True)
        self.model.eval().to(device)

    def extract_features(self, source, **kwargs):
        return (self.model(source.float(), return_dict=True).last_hidden_state,)


def index_for(exp, target):
    import faiss
    import numpy as np
    ix = faiss.IndexFlatL2(768)
    for p in sorted((exp / "extracted").glob("*.npy")):
        x = np.load(p, allow_pickle=False)
        if x.ndim != 2 or x.shape[1] != 768 or not np.isfinite(x).all():
            raise ValueError("Invalid feature file " + p.name)
        ix.add(np.ascontiguousarray(x, dtype="float32"))
    if ix.ntotal < 8:
        raise ValueError("Too few features to build the index.")
    faiss.write_index(ix, str(target))


def run(name, folder, embed, steps, batch, interval, device, legacy, resume, *, spawn=subprocess.Popen, python=sys.executable):
    if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_-]{0,62}", name) or embed not in EMBED:
        raise ValueError("Use a model name with letters, digits, underscores or hyphens.")
    if not (1 <= steps <= 10000000 and 1 <= interval <= 10000000 and 1 <= batch <= 64):
        raise ValueError("Check total steps, save interval and batch size.")
    if device != "CPU":
        import torch
        if not torch.cuda.is_available() or torch.version.hip:
            raise ValueError("This profile requires NVIDIA CUDA or CPU. Select CPU to continue.")
    if legacy and embed != "contentvec":
        raise ValueError("Use ContentVec for Legacy Core 3 or train Spin-v2 from scratch.")
    exp = WORK / "logs" / name
    output = APP.parent / "models" / name
    marker = exp / "ilaria-profile.json"
    profile = dict(embedder=embed, batch=batch, legacy=legacy)
    source = (APP / folder).resolve()
    if resume:
        if not marker.is_file() or json.loads(marker.read_text()) != profile:
            raise ValueError("Resume requires the original model name, batch, pretrained and embedder settings.")
        if not list(exp.glob("G_*.pth")) or not list(exp.glob("D_*.pth")):
            raise ValueError("No matching training checkpoints.")
        if next(exp.glob(f"{name}_*e_{steps}s.pth"),None):
            raise ValueError("Choose a higher total step target to resume.")
    elif (APP.parent/"models"/(name+".pth")).exists() or exp.exists() or output.exists() or (APP / "logs" / name).exists():
        raise ValueError("Name already in use. Resume an existing Redpanda run or choose a new name.")
    elif not source.is_dir() or not folder.strip():
        raise ValueError("Choose a dataset folder.")
    if not resume and (source == WORK.resolve() or source in WORK.resolve().parents):
        raise ValueError("Choose only the folder containing training audio.")
    yield "Checking Redpanda assets and SHA-256 hashes..."
    ensure_packages()
    embedding_path(embed, True)
    verified(WORK/"models/predictors/rmvpe_rvc.pt","6d62215f4306e3ca278246188607209f09af3dc77ed4232efdd069798c4ec193",local=APP/"assets/rmvpe/rmvpe.pt")
    extra = []
    if legacy and not resume:
        for f, sha in CORE.items():
            yield "Verifying Legacy Core 3 " + f
            path = verified(WORK/"models/pretraineds"/f,sha,"https://huggingface.co/lyery/Legacy_Core_3/resolve/0bf280dd3ce92356cd16d4954a37a15f4235d9ca/"+f)
            extra += ["--pretrained-"+f[0].lower(),str(path)]
    for sub in ("assets","rvc/configs"):
        (WORK/sub).mkdir(parents=True,exist_ok=True)
    (WORK/"assets/config.json").write_text('{"precision":"fp32"}')
    shutil.copyfile(ENGINE/"rvc/configs/22000.json", WORK/"rvc/configs/22000.json")
    env = dict(os.environ, PYTHONPATH=os.pathsep.join(map(str,(ENGINE,DEPS))),
               PYTHONUTF8="1",OMP_NUM_THREADS="2",PATH=str(APP)+os.pathsep+os.environ["PATH"])
    if device == "CPU":
        env["CUDA_VISIBLE_DEVICES"] = "-1"

    def stage(module, *args):
        process = spawn([python,"-u","-m",module,*map(str,args)],
            cwd=WORK, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            encoding="utf-8", errors="replace", creationflags=getattr(subprocess,"CREATE_NO_WINDOW",0))
        try:
            for line in process.stdout:
                if line.strip():
                    yield line.strip()
            if process.wait():
                raise RuntimeError(module + " failed. Check the preceding log.")
        finally:
            if process.poll() is None:
                process.terminate()
                process.wait()

    if not resume:
        if not any(f.is_file() and f.suffix.lower() in {".wav",".flac",".mp3",".ogg",".m4a",".opus",".aac",".wma",".aif",".aiff"} for f in source.rglob("*")):
            raise ValueError("No audio found in the selected dataset.")
        exp.mkdir(parents=True, exist_ok=False)
        marker.write_text(json.dumps(profile))
        yield "Preparing 22000 Hz audio and speaker folders"
        yield from stage("shared.preprocess.preprocess",exp,source,22000,1,"Simple",False,0.5,2.5,0.2,"chunk")
        yield from stage("shared.extract.extract",exp,"rmvpe",1,"-" if device=="CPU" else "0",22000,embed,0,"v2")
    yield "Training 22000 Hz • v2 HiFi-GAN NSF • FP32"
    yield from stage("rvc.train.train","--model-name",name,"--sample-rate",22000,
        "--total-steps",steps,"--save-every-steps",interval,"--batch-size",batch,
        "--learning-rate",0.00005,"--d-lr-ratio",0.2,"--save-every-weights",*extra)
    exported = next(exp.glob(f"{name}_*e_{steps}s.pth"),None)
    if not exported:
        raise RuntimeError("The target step was not exported. See the training log.")
    output.mkdir(parents=True,exist_ok=True)
    dest = output / exported.name
    index = output / ("added_"+name+"_"+embed+"_22k.index")
    with tempfile.TemporaryDirectory(dir=output) as temp:
        tmp = Path(temp)
        if not index.exists():
            index_for(exp,tmp/"features.index")
            os.link(tmp/"features.index",index)
        for attempt in range(10):
            try:
                shutil.copyfile(exported,tmp/"voice.pth")
                os.link(tmp/"voice.pth",dest)
                break
            except PermissionError:
                if attempt==9:
                    raise
                time.sleep(min(.2*1.5**attempt,1))
    yield f"Saved {dest.name} and {index.name}. Refresh Inference to select the voice."
