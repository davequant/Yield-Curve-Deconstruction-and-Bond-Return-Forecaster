"""Generator for the CurveCast README banner (docs/images/curvecast-banner.png).

Writes ``banner_<option>.html`` next to this script: an inline-SVG drawing plus the wordmark,
in the same layout as the VolFore and PairTrade banners. Options:

  a  a fitted yield curve through observed par yields
  b  today's curve with a fan of forecast paths
  c  the 10-year yield split into expected short rates and term premium
  d  a stack of curves receding through time

Render at 2x with Playwright, for example (Node)::

    python docs/brand/make_banner.py a
    node -e "const {chromium}=require('playwright');(async()=>{const b=await chromium.launch();\
const p=await b.newPage({viewport:{width:1600,height:480},deviceScaleFactor:2});\
await p.goto('file://'+require('path').resolve('docs/brand/banner_a.html'));await p.waitForTimeout(500);\
await p.screenshot({path:'docs/images/curvecast-banner.png'});await b.close()})()"
"""
import math
import sys
from pathlib import Path

W, H = 1600, 480
X0, X1, YB, YT = 130, 650, 380, 110
A, B, BG, GRID = "#a78bfa", "#f472b6", "#0b1220", "#2a3550"


def curve(n, b0=4.9, b1=-1.4, b2=-1.0, tau=2.0):
    x = n / tau
    l1 = (1 - math.exp(-x)) / x if x > 0 else 1
    return b0 + b1 * l1 + b2 * (l1 - math.exp(-x))


def sx(n):
    return X0 + (X1 - X0) * math.sqrt(n / 30)


def sy(y, lo=3.2, hi=5.2):
    return YB - (y - lo) / (hi - lo) * (YB - YT)


def poly(pts, stroke, w=4.5, extra=""):
    p = " ".join(f"{x:.1f},{y:.1f}" for x, y in pts)
    return f'<polyline points="{p}" fill="none" stroke="{stroke}" stroke-width="{w}" stroke-linecap="round" stroke-linejoin="round" {extra}/>'


def dot(x, y, c, r=6.5):
    return f'<circle cx="{x:.1f}" cy="{y:.1f}" r="{r}" fill="{BG}" stroke="{c}" stroke-width="3"/>'


GRAD = (f'<defs><linearGradient id="g" x1="0" x2="1"><stop offset="0" stop-color="{A}"/>'
        f'<stop offset="1" stop-color="{B}"/></linearGradient></defs>')
NS = [0.08 + i * 0.15 for i in range(200)]


def axes():
    out = [f'<line x1="{X0}" y1="{YB + 18}" x2="{X1}" y2="{YB + 18}" stroke="{GRID}" stroke-width="1.5"/>']
    for n, lab in ((0.25, "3m"), (2, "2y"), (5, "5y"), (10, "10y"), (30, "30y")):
        out.append(f'<line x1="{sx(n):.1f}" y1="{YB + 12}" x2="{sx(n):.1f}" y2="{YB + 24}" stroke="{GRID}" stroke-width="1.5"/>'
                   f'<text x="{sx(n):.1f}" y="{YB + 46}" fill="#61708f" font-size="15" text-anchor="middle" '
                   f'font-family="JetBrains Mono">{lab}</text>')
    return out


def option_a():
    pts = [(sx(n), sy(curve(n))) for n in NS if n <= 30]
    svg = axes() + [poly(pts, "url(#g)", 5)]
    for n, dy in ((0.25, 0.06), (0.5, -0.05), (1, 0.04), (2, -0.06), (3, 0.05), (5, -0.04), (7, 0.05), (10, -0.05),
                  (20, 0.05), (30, -0.04)):
        x, y = sx(n), sy(curve(n) + dy)
        svg.append(f'<line x1="{x:.1f}" y1="{y:.1f}" x2="{x:.1f}" y2="{sy(curve(n)):.1f}" stroke="#4a5a80" stroke-width="1.6" stroke-dasharray="3 4"/>')
        svg.append(dot(x, y, A if n < 5 else B))
    return svg


def option_b():
    svg = axes()
    base = [(sx(n), sy(curve(n))) for n in NS if n <= 10]
    for k, s in enumerate((-0.9, -0.55, -0.25, 0.25, 0.55, 0.9)):
        pts = [(sx(n), sy(curve(n) + s * ((n - 10) / 20) ** 0.8)) for n in NS if 10 < n <= 30]
        svg.append(poly([(sx(10), sy(curve(10)))] + pts, "url(#g)", 2.2, f'opacity="{0.25 + 0.1 * (3 - abs(k - 2.5))}"'))
    svg.append(poly(base, A, 5))
    svg.append(dot(sx(10), sy(curve(10)), B, 8))
    return svg


def option_c():
    svg = axes()
    top = [(sx(n), sy(curve(n))) for n in NS if n <= 30]
    rn = [(sx(n), sy(curve(n) - 0.9 * (1 - math.exp(-n / 6)))) for n in NS if n <= 30]
    area = " ".join(f"{x:.1f},{y:.1f}" for x, y in top) + " " + " ".join(f"{x:.1f},{y:.1f}" for x, y in rn[::-1])
    svg.append(f'<polygon points="{area}" fill="{B}" opacity="0.18"/>')
    svg.append(poly(rn, A, 4, 'stroke-dasharray="2 9"'))
    svg.append(poly(top, "url(#g)", 5))
    svg.append(f'<text x="{sx(22):.1f}" y="{sy(curve(22)) + 34:.1f}" fill="{B}" font-size="17" font-family="JetBrains Mono" text-anchor="middle">term premium</text>')
    return svg


def option_d():
    svg = []
    for k in range(7, -1, -1):
        dx, dy = 40 * k / 7, -22 * k
        b0, b1, b2 = 4.9 - 0.25 * math.sin(k), -1.4 + 0.45 * math.cos(1.3 * k), -1.0 + 0.6 * math.sin(0.9 * k)
        pts = [(sx(n) * 0.86 + 60 + dx, sy(curve(n, b0, b1, b2)) + dy + 40) for n in NS if n <= 30]
        if k == 0:
            svg.append(poly(pts, "url(#g)", 5))
            svg += [dot(*pts[i], A if i < 60 else B) for i in (0, 12, 33, 66, 120, len(pts) - 1)]
        else:
            svg.append(poly(pts, "#4a6496", 1.8, f'opacity="{0.9 - 0.09 * k}"'))
    return svg


def html(svg) -> str:
    return f'''<!doctype html><html><head><meta charset="utf-8"><style>
html,body{{margin:0;background:{BG}}}
.wrap{{width:{W}px;height:{H}px;position:relative;overflow:hidden;background:radial-gradient(900px 420px at 26% 45%,#1f1a44 0%,{BG} 65%);font-family:"Inter Display","Inter",sans-serif}}
svg{{position:absolute;left:0;top:0}}
.word{{position:absolute;left:720px;top:150px;color:#e8eefc;font-size:136px;letter-spacing:-4px;line-height:1}}
.a{{font-weight:300}} .b{{font-weight:700;background:linear-gradient(90deg,{A},{B});-webkit-background-clip:text;background-clip:text;color:transparent}}
.rule{{position:absolute;left:728px;top:298px;width:120px;height:3px;background:{A};border-radius:2px}}
.tag{{position:absolute;left:728px;top:318px;color:#8fa3c8;font:500 24px "JetBrains Mono",monospace}}
</style></head><body><div class="wrap"><svg width="{W}" height="{H}" viewBox="0 0 {W} {H}">{GRAD}
{"".join(svg)}</svg>
<div class="word"><span class="a">Curve</span><span class="b">Cast</span></div><div class="rule"></div>
<div class="tag">Yield curve and bond return forecasting</div></div></body></html>'''


if __name__ == "__main__":
    opts = {"a": option_a, "b": option_b, "c": option_c, "d": option_d}
    for o in (sys.argv[1:] or list(opts)):
        Path(__file__).with_name(f"banner_{o}.html").write_text(html(opts[o]()))
