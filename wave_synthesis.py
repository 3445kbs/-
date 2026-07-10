#!/usr/bin/env python3
"""
wave_synthesis.py
사인파를 여러 개 중첩(합성)했을 때 만들어지는 파형이
합성 개수(항의 개수, n)에 따라 어떻게 변하는지 시각화합니다.

원리:
    사각파/톱니파/삼각파는 특정 진폭·주파수를 가진 사인파들의 무한합(푸리에 급수)으로
    표현할 수 있습니다. 더하는 사인파의 개수(n)가 늘어날수록 합성된 그래프가
    목표 파형에 점점 가까워지는 모습을 확인할 수 있습니다.

사용법:
    python wave_synthesis.py
    python wave_synthesis.py --wave sawtooth
    python wave_synthesis.py --wave triangle --terms 1 2 3 5 10 50
    python wave_synthesis.py --wave square --animate --max-terms 30
"""

import argparse
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.animation as animation
import matplotlib.font_manager as fm

_KOREAN_FONTS = ["NanumGothic", "Malgun Gothic", "AppleGothic", "Noto Sans CJK KR", "Unifont"]
_available = {f.name for f in fm.fontManager.ttflist}
for _font in _KOREAN_FONTS:
    if _font in _available:
        plt.rcParams["font.family"] = _font
        break
plt.rcParams["axes.unicode_minus"] = False


def harmonic_indices(m, wave_type):
    """합성에 실제로 쓰이는 처음 m개 항의 고조파 차수(k)를 반환합니다.

    사각파/삼각파는 홀수 차수(1, 3, 5, ...)만 성분으로 갖기 때문에,
    "합성 개수(m)"는 짝수 차수를 건너뛴 실제 사인파 개수를 의미합니다.
    """
    if wave_type in ("square", "triangle"):
        return [2 * i - 1 for i in range(1, m + 1)]
    if wave_type == "sawtooth":
        return list(range(1, m + 1))
    raise ValueError(f"알 수 없는 파형 종류: {wave_type}")


def harmonic(x, k, wave_type):
    """wave_type 파형의 푸리에 급수에서 차수 k인 사인파 항을 반환합니다."""
    if wave_type == "square":
        return (4 / (np.pi * k)) * np.sin(k * x)
    if wave_type == "sawtooth":
        return ((-1) ** (k + 1)) * (2 / (np.pi * k)) * np.sin(k * x)
    if wave_type == "triangle":
        sign = (-1) ** ((k - 1) // 2)
        return sign * (8 / (np.pi ** 2 * k ** 2)) * np.sin(k * x)
    raise ValueError(f"알 수 없는 파형 종류: {wave_type}")


def target_wave(x, wave_type):
    """합성이 수렴해가는 목표 파형(비교용 점선)을 반환합니다."""
    xm = np.mod(x, 2 * np.pi)
    if wave_type == "square":
        return np.where(xm < np.pi, 1.0, -1.0)
    if wave_type == "sawtooth":
        xc = np.where(xm < np.pi, xm, xm - 2 * np.pi)
        return xc / np.pi
    if wave_type == "triangle":
        return np.where(
            xm < np.pi / 2,
            (2 / np.pi) * xm,
            np.where(
                xm < 3 * np.pi / 2,
                1 - (2 / np.pi) * (xm - np.pi / 2),
                -1 + (2 / np.pi) * (xm - 3 * np.pi / 2),
            ),
        )
    raise ValueError(f"알 수 없는 파형 종류: {wave_type}")


def synthesize(x, n_terms, wave_type):
    """사인파를 n_terms개 더한 합성파를 반환합니다."""
    y = np.zeros_like(x)
    for k in harmonic_indices(n_terms, wave_type):
        y += harmonic(x, k, wave_type)
    return y


def plot_grid(wave_type, terms, out_path):
    x = np.linspace(-2 * np.pi, 2 * np.pi, 2000)
    target = target_wave(x, wave_type)

    cols = 3
    rows = int(np.ceil(len(terms) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(5 * cols, 3.2 * rows), squeeze=False)

    for i, n in enumerate(terms):
        ax = axes[i // cols][i % cols]
        y = synthesize(x, n, wave_type)
        ax.plot(x, target, "--", color="gray", linewidth=1, label="목표 파형")
        ax.plot(x, y, color="tab:blue", linewidth=1.8, label=f"합성 {n}개 항")
        ax.set_title(f"n = {n}")
        ax.set_ylim(-1.6, 1.6)
        ax.axhline(0, color="black", linewidth=0.5)
        ax.legend(fontsize=8, loc="upper right")

    for j in range(len(terms), rows * cols):
        axes[j // cols][j % cols].axis("off")

    fig.suptitle(f"{wave_type} 파 합성: 항의 개수에 따른 그래프 변화", fontsize=14)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"저장됨: {out_path}")


def make_animation(wave_type, max_terms, out_path, fps=2):
    x = np.linspace(-2 * np.pi, 2 * np.pi, 2000)
    target = target_wave(x, wave_type)

    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.plot(x, target, "--", color="gray", linewidth=1, label="목표 파형")
    (sum_line,) = ax.plot([], [], color="tab:blue", linewidth=2, label="합성파")
    ax.set_ylim(-1.6, 1.6)
    ax.axhline(0, color="black", linewidth=0.5)
    ax.legend(loc="upper right")
    title = ax.set_title("")

    def update(n):
        y = synthesize(x, n, wave_type)
        sum_line.set_data(x, y)
        title.set_text(f"{wave_type} 파 합성 — 항 {n}개")
        return sum_line, title

    anim = animation.FuncAnimation(
        fig, update, frames=range(1, max_terms + 1), interval=1000 // fps
    )
    anim.save(out_path, writer=animation.PillowWriter(fps=fps))
    plt.close(fig)
    print(f"저장됨: {out_path}")


def main():
    parser = argparse.ArgumentParser(description="파동 합성 개수에 따른 그래프 변화 시각화")
    parser.add_argument("--wave", choices=["square", "sawtooth", "triangle"], default="square")
    parser.add_argument("--terms", type=int, nargs="+", default=[1, 2, 3, 5, 10, 50])
    parser.add_argument("--animate", action="store_true", help="항이 늘어나는 과정을 gif로 저장")
    parser.add_argument("--max-terms", type=int, default=30, help="애니메이션에서 사용할 최대 항 개수")
    parser.add_argument("--fps", type=int, default=2)
    parser.add_argument("--output", default="wave_synthesis", help="출력 파일 접두사")
    args = parser.parse_args()

    out_dir = Path(".")
    plot_grid(args.wave, args.terms, out_dir / f"{args.output}_{args.wave}_grid.png")

    if args.animate:
        make_animation(
            args.wave, args.max_terms, out_dir / f"{args.output}_{args.wave}.gif", fps=args.fps
        )


if __name__ == "__main__":
    main()
