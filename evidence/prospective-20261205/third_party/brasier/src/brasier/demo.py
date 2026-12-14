"""Renders a scripted-team episode: PNG keyframes, an animated GIF and an HTML viewer."""
import argparse
from pathlib import Path

import jax
import numpy as np
from PIL import Image

from brasier.env import EnvConfig, Brasier
from brasier.policies import ScriptedTeam, rollout
from brasier.render import Renderer

VIEWER = """<!doctype html><meta charset="utf-8"><title>Brasier episode</title>
<style>body{{margin:0;background:#10131e;color:#e2e6f0;font:14px monospace;display:grid;place-items:center;min-height:100vh}}
img{{image-rendering:pixelated;width:min(98vw,{w}px);height:auto}}</style>
<img src="episode.gif" alt="Brasier episode, seed {seed}"><p>seed {seed} | {summary}</p>"""


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--steps", type=int, default=None)
    ap.add_argument("--scale", type=int, default=2, help="upscaling of the PNG keyframes")
    ap.add_argument("--substeps", type=int, default=2, help="interpolated frames per env step")
    ap.add_argument("--fps", type=int, default=10)
    ap.add_argument("--no-fog", action="store_true")
    ap.add_argument("--output", default="outputs/demo")
    a = ap.parse_args(argv)
    out = Path(a.output)
    out.mkdir(parents=True, exist_ok=True)
    env = Brasier(EnvConfig())
    traj, rewards = jax.jit(lambda k: rollout(env, ScriptedTeam(env), k, a.steps))(jax.random.PRNGKey(a.seed))
    r = Renderer(env, scale=1, fog=not a.no_fog)
    done = np.asarray(traj.done)
    last = int(np.argmax(done)) if done.any() else len(done) - 1
    for t in sorted({0, min(10, last), last // 3, 2 * last // 3, last}):
        im = r.render(jax.tree.map(lambda x: x[t], traj))
        Image.fromarray(im.repeat(a.scale, 0).repeat(a.scale, 1)).save(out / f"frame_{t:03d}.png")
    frames = r.episode_frames(traj, substeps=a.substeps)
    r.save(frames, out / "episode.gif", fps=a.fps)
    final = jax.tree.map(lambda x: x[last], traj)
    m = {k: round(float(v), 3) for k, v in env.metrics(final).items()}
    summary = (f"{last} steps, houses lost {int(m['houses_lost'])}, land burnt {100 * m['burnt_fraction']:.0f}%, "
               f"fires put out {int(m['extinguished'])}, return {float(rewards.sum()):.1f}")
    (out / "index.html").write_text(VIEWER.format(w=frames[0].shape[1] * 2, seed=a.seed, summary=summary))
    print(summary)
    print("wrote", out.resolve())


if __name__ == "__main__":
    main()
