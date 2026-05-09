#!/usr/bin/env python3
"""
Token tracker for Claude Code sessions.
Estimates and logs token usage per conversation.

Usage:
  python update_token_tracker.py --input 50000 --output 8000 --cache-hit 30000 --cache-miss 20000
  python update_token_tracker.py --estimate --chars-in 150000 --chars-out 24000
  python update_token_tracker.py --show
  python update_token_tracker.py --new-session
  python update_token_tracker.py --end-session
"""
import json, sys, os, argparse, logging
logger = logging.getLogger(__name__)
from datetime import datetime, timezone

TRACKER_PATH = os.path.join(os.path.dirname(os.path.dirname(__file__)), ".deep_read_token_tracker.json")

def load():
    with open(TRACKER_PATH, "r", encoding="utf-8") as f:
        return json.load(f)

def save(data):
    with open(TRACKER_PATH, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)
    # Auto-rebuild dashboard
    try:
        import subprocess, sys
        subprocess.run([sys.executable, os.path.join(os.path.dirname(os.path.abspath(__file__)), "build_dashboard.py")],
                       capture_output=True, cwd=os.path.dirname(os.path.dirname(os.path.abspath(__file__))), timeout=300)
    except Exception as e:
        logger.debug("Dashboard rebuild failed: %s", e)

def estimate_tokens(char_count, lang="mixed"):
    """Rough token estimation: ~3 chars/token for mixed CN/EN code"""
    if lang == "cn":
        return int(char_count / 2)
    elif lang == "en":
        return int(char_count / 4)
    return int(char_count / 3)

def format_k(n):
    if n >= 1000000:
        return f"{n/1000000:.1f}M"
    if n >= 1000:
        return f"{n/1000:.1f}K"
    return str(n)

def bar(pct, width=20):
    filled = int(pct / 100 * width)
    return "[" + "#" * filled + "." * (width - filled) + "]"

def show_dashboard(data):
    s = data.get("current_session", {})
    t = data.get("totals", {})
    budget = data.get("budget_per_session", 500000)

    sess_input = s.get("input_tokens", 0)
    sess_output = s.get("output_tokens", 0)
    sess_total = sess_input + sess_output
    sess_pct = min(100, int(sess_total / budget * 100))

    cache_hit = s.get("cache_hit", 0)
    cache_miss = s.get("cache_miss", 0)
    cache_total = cache_hit + cache_miss
    hit_rate = int(cache_hit / cache_total * 100) if cache_total > 0 else 0

    total_all = t.get("total_input_tokens", 0) + t.get("total_output_tokens", 0)

    sid = s.get('session_id') or 'N/A'

    print()
    print("+==============================================================+")
    print("|              Claude Code Token Dashboard                     |")
    print("+--------------------------------------------------------------+")
    print(f"| Session: {str(sid)[:50]}")
    print(f"| Status: {s.get('status', 'idle')}  |  Msgs: {s.get('messages', 0)}  |  Agents: {s.get('agents_spawned', 0)}")
    print("+--------------------------------------------------------------+")
    print(f"| Session Token: {bar(sess_pct)} {sess_pct}%")
    print(f"|   Input:  {format_k(sess_input)}")
    print(f"|   Output: {format_k(sess_output)}")
    print(f"|   Total:  {format_k(sess_total)} / {format_k(budget)}")
    print(f"|")
    print(f"| Cache Hit Rate: {bar(hit_rate)} {hit_rate}%")
    print(f"|   Hit:   {format_k(cache_hit)}")
    print(f"|   Miss:  {format_k(cache_miss)}")
    print(f"|")
    print(f"| Cumulative ({t.get('total_sessions', 0)} sessions):")
    print(f"|   Total Input:  {format_k(t.get('total_input_tokens', 0))}")
    print(f"|   Total Output: {format_k(t.get('total_output_tokens', 0))}")
    print(f"|   Total Cache:  hit {format_k(t.get('total_cache_hit', 0))} / miss {format_k(t.get('total_cache_miss', 0))}")
    print(f"|   Grand Total:  {format_k(total_all)}")
    print("+==============================================================+")
    print()

def new_session(data):
    now = datetime.now(timezone.utc).isoformat()
    sid = now[:19].replace(":", "").replace("-", "")
    # Save current session if active
    cs = data.get("current_session", {})
    if cs.get("session_id") and cs.get("input_tokens", 0) > 0:
        data["sessions"].append(dict(cs))
        t = data["totals"]
        t["total_sessions"] += 1
        t["total_input_tokens"] += cs.get("input_tokens", 0)
        t["total_output_tokens"] += cs.get("output_tokens", 0)
        t["total_cache_hit"] += cs.get("cache_hit", 0)
        t["total_cache_miss"] += cs.get("cache_miss", 0)
        t["total_estimated_tokens"] = t["total_input_tokens"] + t["total_output_tokens"]
    data["current_session"] = {
        "session_id": sid,
        "started_at": now,
        "input_tokens": 0,
        "output_tokens": 0,
        "cache_hit": 0,
        "cache_miss": 0,
        "messages": 0,
        "tool_calls": 0,
        "agents_spawned": 0,
        "status": "running"
    }
    save(data)
    print(f"新会话已创建: {sid}")

def end_session(data):
    cs = data.get("current_session", {})
    if cs.get("session_id"):
        cs["status"] = "ended"
        cs["ended_at"] = datetime.now(timezone.utc).isoformat()
        data["sessions"].append(dict(cs))
        t = data["totals"]
        t["total_sessions"] += 1
        t["total_input_tokens"] += cs.get("input_tokens", 0)
        t["total_output_tokens"] += cs.get("output_tokens", 0)
        t["total_cache_hit"] += cs.get("cache_hit", 0)
        t["total_cache_miss"] += cs.get("cache_miss", 0)
        t["total_estimated_tokens"] = t["total_input_tokens"] + t["total_output_tokens"]
        data["current_session"] = {
            "session_id": None, "started_at": None,
            "input_tokens": 0, "output_tokens": 0,
            "cache_hit": 0, "cache_miss": 0,
            "messages": 0, "tool_calls": 0,
            "agents_spawned": 0, "status": "idle"
        }
        save(data)
        print("会话已结束并归档")

def update_tokens(data, input_tk=0, output_tk=0, cache_hit=0, cache_miss=0, messages=0, tools=0, agents=0):
    cs = data["current_session"]
    if not cs.get("session_id"):
        new_session(data)
        cs = data["current_session"]
    cs["input_tokens"] += input_tk
    cs["output_tokens"] += output_tk
    cs["cache_hit"] += cache_hit
    cs["cache_miss"] += cache_miss
    cs["messages"] += messages
    cs["tool_calls"] += tools
    cs["agents_spawned"] += agents
    save(data)
    show_dashboard(data)

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--show", action="store_true")
    p.add_argument("--new-session", action="store_true")
    p.add_argument("--end-session", action="store_true")
    p.add_argument("--input", type=int, default=0)
    p.add_argument("--output", type=int, default=0)
    p.add_argument("--cache-hit", type=int, default=0)
    p.add_argument("--cache-miss", type=int, default=0)
    p.add_argument("--messages", type=int, default=0)
    p.add_argument("--tools", type=int, default=0)
    p.add_argument("--agents", type=int, default=0)
    p.add_argument("--estimate", action="store_true")
    p.add_argument("--chars-in", type=int, default=0)
    p.add_argument("--chars-out", type=int, default=0)
    args = p.parse_args()

    data = load()

    if args.new_session:
        new_session(data)
        return
    if args.end_session:
        end_session(data)
        return
    if args.show:
        show_dashboard(data)
        return

    if args.estimate:
        input_tk = estimate_tokens(args.chars_in)
        output_tk = estimate_tokens(args.chars_out)
        # Estimate cache: ~60% hit for continuing conversations
        cache_hit = int(input_tk * 0.6)
        cache_miss = input_tk - cache_hit
        update_tokens(data, input_tk, output_tk, cache_hit, cache_miss, args.messages, args.tools, args.agents)
    else:
        update_tokens(data, args.input, args.output, args.cache_hit, args.cache_miss, args.messages, args.tools, args.agents)

if __name__ == "__main__":
    main()
