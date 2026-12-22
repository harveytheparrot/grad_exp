import argparse
import sys

import torch


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["B", "C", "D", "E"], default="C")
    parser.add_argument("--whisper_model", default="turbo")
    parser.add_argument("--wav2vec2_model", default="xls_r_300m")
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("device:", device)
    if device == "cpu":
        raise RuntimeError("This smoke test requires CUDA because the upstream models are large.")

    from model.wav2vec2_whisper_lcnn_fusion import Model

    model = Model(
        device=device,
        whisper_model_name=args.whisper_model,
        wav2vec2_model_name=args.wav2vec2_model,
        fusion_mode=args.mode,
    ).to(device)
    model.eval()

    # 5 seconds at 16 kHz, matching the Whisper 5-second encoder.
    x = torch.randn(1, 16000 * 5, device=device)
    x_len = torch.tensor([16000 * 5], device=device, dtype=torch.long)

    with torch.no_grad():
        output = model(x, x_len)

    print("mode:", args.mode)
    print("input:", tuple(x.shape))
    print("output:", tuple(output.shape))
    print("output finite:", bool(torch.isfinite(output).all()))

    if output.shape != (1, 2):
        raise RuntimeError(f"Unexpected output shape: {tuple(output.shape)}")
    if not torch.isfinite(output).all():
        raise RuntimeError("Model output contains NaN or Inf")
    print("SMOKE TEST PASSED")


if __name__ == "__main__":
    main()
