import torch

from infer.lib.infer_pack.models_onnx import SynthesizerTrnMsNSFsidM


def export_onnx(ModelPath, ExportedPath):
    cpt = torch.load(ModelPath, map_location="cpu", weights_only=True)
    from ilaria.ilaria_vocoder import checkpoint_vocoder, weights_for_runtime

    if not isinstance(cpt, dict) or not isinstance(cpt.get("config"), list) or len(cpt["config"]) != 18 or not isinstance(cpt.get("weight"), dict):
        raise ValueError("Choose an inference-ready RVC .pth with its voice configuration and weights.")
    if checkpoint_vocoder(cpt) != "HiFi-GAN" or cpt.get("f0", 1) not in (1, "1"):
        raise ValueError("ONNX export supports HiFi-GAN RVC models with Pitch Guidance enabled.")
    cpt["config"][-3] = cpt["weight"]["emb_g.weight"].shape[0]
    vec_channels = 256 if cpt.get("version", "v1") == "v1" else 768

    test_phone = torch.rand(1, 200, vec_channels)  # hidden unit
    test_phone_lengths = torch.tensor([200]).long()  # hidden unit 长度（貌似没啥用）
    test_pitch = torch.randint(size=(1, 200), low=5, high=255)  # 基频（单位赫兹）
    test_pitchf = torch.rand(1, 200)  # nsf基频
    test_ds = torch.LongTensor([0])  # 说话人ID
    test_rnd = torch.rand(1, 192, 200)  # 噪声（加入随机因子）

    device = "cpu"  # 导出时设备（不影响使用模型）

    if cpt["config"][-1] == 22000:
        from ilaria_redpanda import generator

        class Native22(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.model = generator(cpt)

            def forward(self, phone, phone_lengths, pitch, pitchf, ds, rnd):
                g = self.model.emb_g(ds).unsqueeze(-1)
                mean, logs, mask = self.model.enc_p(phone, pitch, phone_lengths, None)
                latent = (mean + torch.exp(logs) * rnd * 0.66666) * mask
                z = self.model.flow(latent, mask, g=g, reverse=True)
                return self.model.dec(z * mask, pitchf, g=g)

        net_g = Native22().eval()
    else:
        net_g = SynthesizerTrnMsNSFsidM(
            *cpt["config"], is_half=False, version=cpt.get("version", "v1")
        )  # fp32导出（C++要支持fp16必须手动将内存重新排列所以暂时不用fp16）
        from ilaria_onnx_compat import prepare_onnx_trace

        prepare_onnx_trace(net_g)
        net_g.eval()
        del net_g.enc_q
        weights = {key: value for key, value in cpt["weight"].items() if not key.startswith("enc_q.")}
        net_g.load_state_dict(weights_for_runtime(weights), strict=True)
    input_names = ["phone", "phone_lengths", "pitch", "pitchf", "ds", "rnd"]
    output_names = [
        "audio",
    ]
    # net_g.construct_spkmixmap(n_speaker) 多角色混合轨道导出
    torch.onnx.export(
        net_g,
        (
            test_phone.to(device),
            test_phone_lengths.to(device),
            test_pitch.to(device),
            test_pitchf.to(device),
            test_ds.to(device),
            test_rnd.to(device),
        ),
        ExportedPath,
        dynamic_axes={
            "phone": [1],
            "pitch": [1],
            "pitchf": [1],
            "rnd": [2],
        },
        do_constant_folding=False,
        opset_version=17,
        dynamo=False,
        verbose=False,
        input_names=input_names,
        output_names=output_names,
    )
    return "Finished"
