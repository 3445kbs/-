#!/usr/bin/env python3
"""
vocal_remover.py
MP3 파일에서 사람 목소리(보컬/웃음소리 포함)를 제거하고
악기 소리만 남긴 파일을 저장합니다.

사용법:
    python vocal_remover.py input.mp3
    python vocal_remover.py input.mp3 --output output.mp3
    python vocal_remover.py input.mp3 --model htdemucs_ft  (더 정확, 느림)
"""

import argparse
import sys
from pathlib import Path


def check_dependencies():
    missing = []
    try:
        import torch
    except ImportError:
        missing.append("torch")
    try:
        import demucs
    except ImportError:
        missing.append("demucs")
    try:
        import torchaudio
    except ImportError:
        missing.append("torchaudio")
    if missing:
        print("필요한 패키지가 없습니다. 아래 명령어로 설치하세요:")
        print(f"  pip install {' '.join(missing)}")
        if "demucs" in missing:
            print("  pip install demucs")
        sys.exit(1)


def remove_vocals(input_path: str, output_path: str = None, model_name: str = "htdemucs"):
    import torch
    import torchaudio
    from demucs.pretrained import get_model
    from demucs.apply import apply_model

    input_path = Path(input_path)
    if not input_path.exists():
        print(f"오류: 파일을 찾을 수 없습니다: {input_path}")
        sys.exit(1)

    if output_path is None:
        output_path = input_path.with_stem(input_path.stem + "_no_vocals").with_suffix(".mp3")
    output_path = Path(output_path)

    print(f"입력: {input_path}")
    print(f"출력: {output_path}")
    print(f"모델: {model_name}")
    print("모델 로딩 중...")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"디바이스: {device}")

    model = get_model(model_name)
    model.to(device)
    model.eval()

    print("오디오 파일 로딩 중...")
    wav, sr = torchaudio.load(input_path)

    # 모델이 요구하는 샘플레이트로 변환
    if sr != model.samplerate:
        resampler = torchaudio.transforms.Resample(sr, model.samplerate)
        wav = resampler(wav)
        sr = model.samplerate

    # 스테레오 확인 (모델은 stereo 기대)
    if wav.shape[0] == 1:
        wav = wav.repeat(2, 1)
    elif wav.shape[0] > 2:
        wav = wav[:2]

    wav = wav.to(device)

    print("음원 분리 중... (시간이 걸릴 수 있습니다)")
    with torch.no_grad():
        sources = apply_model(model, wav.unsqueeze(0), device=device, progress=True)

    # sources shape: (1, num_sources, channels, samples)
    sources = sources.squeeze(0)
    source_names = model.sources  # 예: ['drums', 'bass', 'other', 'vocals']

    print(f"분리된 트랙: {source_names}")

    # vocals 트랙 인덱스 찾기
    vocal_indices = [i for i, name in enumerate(source_names) if "vocal" in name.lower()]
    if not vocal_indices:
        print("경고: vocals 트랙을 찾지 못했습니다. 모든 트랙을 합칩니다.")
        instrumental = sources.sum(0)
    else:
        # vocals 제외하고 나머지 합산
        instrumental = sum(
            sources[i] for i in range(len(source_names)) if i not in vocal_indices
        )
        removed = [source_names[i] for i in vocal_indices]
        kept = [source_names[i] for i in range(len(source_names)) if i not in vocal_indices]
        print(f"제거된 트랙: {removed}")
        print(f"유지된 트랙: {kept}")

    # CPU로 이동 후 저장
    instrumental = instrumental.cpu()

    # torchaudio로 저장 (mp3는 ffmpeg 필요, wav로 저장 후 변환 or 직접 mp3)
    if output_path.suffix.lower() == ".mp3":
        # 임시 wav 저장 후 mp3 변환
        tmp_wav = output_path.with_suffix(".wav")
        torchaudio.save(str(tmp_wav), instrumental, sr)
        _convert_to_mp3(tmp_wav, output_path)
        tmp_wav.unlink(missing_ok=True)
    else:
        torchaudio.save(str(output_path), instrumental, sr)

    print(f"\n완료! 저장됨: {output_path}")


def _convert_to_mp3(wav_path: Path, mp3_path: Path):
    import subprocess
    try:
        subprocess.run(
            ["ffmpeg", "-y", "-i", str(wav_path), "-codec:a", "libmp3lame", "-q:a", "2", str(mp3_path)],
            check=True,
            capture_output=True,
        )
    except FileNotFoundError:
        # ffmpeg 없으면 wav로 저장
        import shutil
        fallback = mp3_path.with_suffix(".wav")
        shutil.copy(wav_path, fallback)
        print(f"ffmpeg가 없어 WAV로 저장했습니다: {fallback}")
    except subprocess.CalledProcessError as e:
        print(f"mp3 변환 오류: {e.stderr.decode()}")
        import shutil
        shutil.copy(wav_path, mp3_path.with_suffix(".wav"))


def main():
    parser = argparse.ArgumentParser(
        description="MP3에서 사람 목소리(보컬/웃음소리)를 제거합니다."
    )
    parser.add_argument("input", help="입력 MP3 파일 경로")
    parser.add_argument("--output", "-o", help="출력 파일 경로 (기본: input_no_vocals.mp3)")
    parser.add_argument(
        "--model",
        "-m",
        default="htdemucs",
        choices=["htdemucs", "htdemucs_ft", "htdemucs_6s", "mdx_extra"],
        help=(
            "분리 모델 선택 (기본: htdemucs)\n"
            "  htdemucs     - 빠르고 균형잡힌 성능\n"
            "  htdemucs_ft  - 더 정확, 느림\n"
            "  htdemucs_6s  - 6-stem 분리\n"
            "  mdx_extra    - MDX 기반, 보컬 제거에 특화"
        ),
    )
    args = parser.parse_args()

    check_dependencies()
    remove_vocals(args.input, args.output, args.model)


if __name__ == "__main__":
    main()
