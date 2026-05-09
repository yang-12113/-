#!/usr/bin/env python3
"""生成 Token 追踪仪表盘 (中文)"""
import json, os
from datetime import datetime

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT = os.path.dirname(SCRIPT_DIR)
TRACKER = os.path.join(PROJECT, ".deep_read_token_tracker.json")
OUT = os.path.join(PROJECT, ".deep_read_dashboard.html")

def fmt(n):
    if n >= 1000000: return f"{n/1000000:.1f}M"
    if n >= 1000: return f"{n/1000:.1f}K"
    return str(n)

def build():
    with open(TRACKER, "r", encoding="utf-8") as fh:
        data = json.load(fh)

    s = data.get("current_session", {})
    t = data.get("totals", {})
    P = data.get("budget_per_session", 500000)
    sessions = data.get("sessions", [])

    si = s.get("input_tokens", 0)
    so = s.get("output_tokens", 0)
    st = si + so
    sp = min(100, int(st / P * 100)) if P else 0

    ch = s.get("cache_hit", 0)
    cm = s.get("cache_miss", 0)
    ct = ch + cm
    hr = int(ch / ct * 100) if ct > 0 else 0

    gt = t.get("total_input_tokens", 0) + t.get("total_output_tokens", 0)
    ns = t.get("total_sessions", 0)
    avg = int(gt / ns) if ns > 0 else 0

    all_sessions = list(sessions)
    if s.get("session_id"):
        all_sessions.append(s)

    hist_rows = ""
    for x in all_sessions:
        inp = x.get("input_tokens", 0)
        out = x.get("output_tokens", 0)
        tot = inp + out
        pct = min(100, int(tot / P * 100)) if P else 0
        status = x.get("status", "idle")
        if status == "ended":
            tag = '<span style="background:#238636;color:#fff;padding:1px 5px;border-radius:3px;font-size:10px">已结束</span>'
        elif status == "running":
            tag = '<span style="background:#1f6feb;color:#fff;padding:1px 5px;border-radius:3px;font-size:10px">运行中</span>'
        else:
            tag = '<span style="background:#484f58;color:#c9d1d9;padding:1px 5px;border-radius:3px;font-size:10px">空闲</span>'
        sid = str(x.get("session_id", "N/A"))[:16]
        hist_rows += f'''<div style="display:flex;align-items:center;gap:8px;padding:4px 0;border-bottom:1px solid #21262d;font-size:11px">
          <span style="width:130px;color:#8b949e;overflow:hidden;text-overflow:ellipsis;white-space:nowrap">{sid}</span>
          {tag}
          <div style="flex:1;height:10px;background:#21262d;border-radius:3px;overflow:hidden"><div style="height:100%;width:{pct}%;background:#58a6ff;border-radius:3px"></div></div>
          <span style="width:180px;text-align:right;color:#8b949e;font-size:10px">输入:{fmt(inp)} 输出:{fmt(out)} 缓存:{fmt(x.get("cache_hit",0))}/{fmt(x.get("cache_miss",0))}</span>
        </div>'''

    if not hist_rows:
        hist_rows = '<div style="color:#8b949e;font-size:11px">暂无会话记录</div>'

    html = f'''<!DOCTYPE html>
<html lang="zh">
<head>
<meta charset="UTF-8">
<title>Claude Code Token 仪表盘</title>
<style>
*{{margin:0;padding:0;box-sizing:border-box}}
body{{background:#0d1117;color:#c9d1d9;font-family:'Microsoft YaHei','Segoe UI',Consolas,monospace;padding:12px;font-size:13px}}
.row{{display:flex;gap:10px;margin-bottom:10px}}
.card{{background:#161b22;border:1px solid #30363d;border-radius:8px;padding:12px;flex:1}}
.card h3{{color:#58a6ff;font-size:12px;margin-bottom:8px}}
.bar-wrap{{background:#21262d;border-radius:4px;height:18px;overflow:hidden;margin:4px 0}}
.bar-fill{{height:100%;border-radius:4px}}
.big-num{{font-size:32px;font-weight:bold;line-height:1}}
.sub{{font-size:11px;color:#8b949e}}
.grid2{{display:grid;grid-template-columns:1fr 1fr;gap:6px}}
.grid3{{display:grid;grid-template-columns:1fr 1fr 1fr;gap:6px}}
.stat{{text-align:center;padding:6px;background:#0d1117;border-radius:6px}}
.stat .v{{font-size:20px;font-weight:bold}}
.stat .l{{font-size:10px;color:#8b949e;margin-top:2px}}
.green{{color:#3fb950}}.blue{{color:#58a6ff}}.orange{{color:#f0883e}}.yellow{{color:#d29922}}.purple{{color:#bc8cff}}
</style>
</head>
<body>
<div class="row">
  <div class="card" style="flex:2">
    <h3>当前会话</h3>
    <div style="display:flex;align-items:baseline;gap:12px">
      <span class="big-num blue">{sp}%</span>
      <div>
        <div class="sub">会话ID: {str(s.get("session_id") or "无")[:20]}</div>
        <div class="sub">状态: {"运行中" if s.get("status")=="running" else "已结束" if s.get("status")=="ended" else "空闲"} | 消息: {s.get("messages",0)} | Agent: {s.get("agents_spawned",0)}</div>
      </div>
    </div>
    <div class="bar-wrap"><div class="bar-fill" style="width:{sp}%;background:linear-gradient(90deg,#238636,#3fb950)"></div></div>
    <div class="grid3" style="margin-top:8px">
      <div class="stat"><div class="v blue">{fmt(si)}</div><div class="l">输入Token</div></div>
      <div class="stat"><div class="v green">{fmt(so)}</div><div class="l">输出Token</div></div>
      <div class="stat"><div class="v orange">{fmt(st)}</div><div class="l">会话合计</div></div>
    </div>
  </div>
  <div class="card">
    <h3>缓存命中率</h3>
    <div style="text-align:center;padding:8px 0">
      <div class="big-num yellow">{hr}%</div>
      <div class="sub">命中率</div>
    </div>
    <div class="bar-wrap"><div class="bar-fill" style="width:{hr}%;background:linear-gradient(90deg,#d29922,#3fb950)"></div></div>
    <div class="grid2" style="margin-top:8px">
      <div class="stat"><div class="v green">{fmt(ch)}</div><div class="l">缓存命中</div></div>
      <div class="stat"><div class="v orange">{fmt(cm)}</div><div class="l">缓存未命中</div></div>
    </div>
  </div>
</div>
<div class="row">
  <div class="card">
    <h3>累计统计</h3>
    <div class="grid3">
      <div class="stat"><div class="v blue">{ns}</div><div class="l">总会话数</div></div>
      <div class="stat"><div class="v green">{fmt(gt)}</div><div class="l">总Token</div></div>
      <div class="stat"><div class="v purple">{fmt(avg)}</div><div class="l">平均/会话</div></div>
    </div>
    <div class="grid2" style="margin-top:6px">
      <div class="stat"><div class="v blue">{fmt(t.get("total_input_tokens",0))}</div><div class="l">总输入</div></div>
      <div class="stat"><div class="v green">{fmt(t.get("total_output_tokens",0))}</div><div class="l">总输出</div></div>
    </div>
    <div class="grid2" style="margin-top:6px">
      <div class="stat"><div class="v yellow">{fmt(t.get("total_cache_hit",0))}</div><div class="l">总缓存命中</div></div>
      <div class="stat"><div class="v orange">{fmt(t.get("total_cache_miss",0))}</div><div class="l">总缓存未命中</div></div>
    </div>
  </div>
  <div class="card">
    <h3>会话活动</h3>
    <div class="grid2">
      <div class="stat"><div class="v blue">{s.get("messages",0)}</div><div class="l">消息数</div></div>
      <div class="stat"><div class="v green">{s.get("tool_calls",0)}</div><div class="l">工具调用</div></div>
    </div>
    <div style="margin-top:6px">
      <div class="stat"><div class="v purple">{s.get("agents_spawned",0)}</div><div class="l">Agent数</div></div>
    </div>
    <div style="margin-top:8px;font-size:10px;color:#8b949e">
      <div>预算: {fmt(P)} tokens/会话</div>
      <div>剩余: <span class="green">{fmt(max(0, P - st))}</span></div>
    </div>
  </div>
</div>
<div class="card">
  <h3>会话历史</h3>
  {hist_rows}
</div>
<div style="color:#3fb950;font-size:10px;margin-top:6px;text-align:right">最后更新: {datetime.now().strftime("%H:%M:%S")}</div>
</body>
</html>'''

    with open(OUT, "w", encoding="utf-8") as fh:
        fh.write(html)

if __name__ == "__main__":
    build()
